/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright (C) 2023, Linaro Ltd
 * Copyright (C) 2023-2025 Red Hat Inc.
 *
 * Authors:
 * Hans de Goede <hdegoede@redhat.com>
 *
 * CPU based debayering class
 */

#include "debayer_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define LIBCAM_USE_NEON 1
#endif
#include <stdlib.h>
#include <sys/ioctl.h>
#include <time.h>
#include <utility>

#include <linux/dma-buf.h>

#include <libcamera/formats.h>

#include "libcamera/internal/bayer_format.h"
#include "libcamera/internal/dma_buf_allocator.h"
#include "libcamera/internal/framebuffer.h"
#include "libcamera/internal/camera_manager.h"
#include "libcamera/internal/global_configuration.h"
#include "libcamera/internal/mapped_framebuffer.h"

namespace libcamera {

/**
 * \class DebayerCpu
 * \brief Class for debayering on the CPU
 *
 * Implementation for CPU based debayering
 */

/**
 * \brief Constructs a DebayerCpu object
 * \param[in] stats Pointer to the stats object to use
 * \param[in] configuration The global configuration
 */
DebayerCpu::DebayerCpu(std::unique_ptr<SwStatsCpu> stats, const CameraManager &cm)
	: Debayer(cm), stats_(std::move(stats))
{
	const GlobalConfiguration &configuration = cm._d()->configuration();

	/*
	 * Reading from uncached buffers may be very slow.
	 * In such a case, it's better to copy input buffer data to normal memory.
	 * But in case of cached buffers, copying the data is unnecessary overhead.
	 * enable_input_memcpy_ makes this behavior configurable.  At the moment, we
	 * always set it to true as the safer choice but this should be changed in
	 * future.
	 *
	 * \todo Make memcpy automatic based on runtime detection of platform
	 * capabilities.
	 */
	enableInputMemcpy_ =
		configuration.option<bool>({ "software_isp", "copy_input_buffer" }).value_or(true);

	skipBeforeMeasure_ = configuration.option<unsigned int>(
						  { "software_isp", "measure", "skip" })
				     .value_or(skipBeforeMeasure_);
	framesToMeasure_ = configuration.option<unsigned int>(
						{ "software_isp", "measure", "number" })
				   .value_or(framesToMeasure_);

	/* Initialize color lookup tables */
	for (unsigned int i = 0; i < DebayerParams::kRGBLookupSize; i++) {
		red_[i] = green_[i] = blue_[i] = i;
		redCcm_[i] = { static_cast<int16_t>(i), 0, 0 };
		greenCcm_[i] = { 0, static_cast<int16_t>(i), 0 };
		blueCcm_[i] = { 0, 0, static_cast<int16_t>(i) };
	}
}

DebayerCpu::~DebayerCpu()
{
	stopWorkerPool();
}

void DebayerCpu::ensureWorkerPool()
{
	if (poolStarted_)
		return;
	poolStop_ = false;
	poolJobSeq_ = 0;
	poolPending_ = 0;
	for (unsigned int i = 0; i < kNumBands - 1; i++)
		workers_[i] = std::thread(&DebayerCpu::workerLoop, this, i + 1);
	poolStarted_ = true;
}

void DebayerCpu::stopWorkerPool()
{
	if (!poolStarted_)
		return;
	{
		std::lock_guard<std::mutex> lock(poolMutex_);
		poolStop_ = true;
	}
	poolCv_.notify_all();
	for (unsigned int i = 0; i < kNumBands - 1; i++) {
		if (workers_[i].joinable())
			workers_[i].join();
	}
	poolStarted_ = false;
}

void DebayerCpu::workerLoop(unsigned int bandIdx)
{
	uint64_t seenSeq = 0;
	for (;;) {
		const uint8_t *baseSrc;
		uint8_t *baseDst;
		unsigned int y0, y1;
		{
			std::unique_lock<std::mutex> lock(poolMutex_);
			poolCv_.wait(lock, [&]() { return poolStop_ || poolJobSeq_ != seenSeq; });
			if (poolStop_)
				return;
			seenSeq = poolJobSeq_;
			baseSrc = poolSrc_;
			baseDst = poolDst_;
			y0 = poolBandStart_[bandIdx];
			y1 = poolBandEnd_[bandIdx];
		}

		if (y1 > y0)
			process2Band(bandIdx, baseSrc, baseDst, y0, y1);

		{
			std::lock_guard<std::mutex> lock(poolMutex_);
			if (--poolPending_ == 0)
				poolDoneCv_.notify_one();
		}
	}
}

#define DECLARE_SRC_POINTERS(pixel_t)                            \
	const pixel_t *prev = (const pixel_t *)src[0] + xShift_; \
	const pixel_t *curr = (const pixel_t *)src[1] + xShift_; \
	const pixel_t *next = (const pixel_t *)src[2] + xShift_;

#define GAMMA(value) \
	*dst++ = gammaLut_[std::clamp(value, 0, static_cast<int>(gammaLut_.size()) - 1)]

#define STORE_PIXEL(b_, g_, r_)                                        \
	if constexpr (ccmEnabled) {                                    \
		const DebayerParams::CcmColumn &blue = blueCcm_[b_];   \
		const DebayerParams::CcmColumn &green = greenCcm_[g_]; \
		const DebayerParams::CcmColumn &red = redCcm_[r_];     \
		GAMMA(blue.b + green.b + red.b);                       \
		GAMMA(blue.g + green.g + red.g);                       \
		GAMMA(blue.r + green.r + red.r);                       \
	} else {                                                       \
		*dst++ = blue_[b_];                                    \
		*dst++ = green_[g_];                                   \
		*dst++ = red_[r_];                                     \
	}                                                              \
	if constexpr (addAlphaByte)                                    \
		*dst++ = 255;                                          \
	x++;

/*
 * RGR
 * GBG
 * RGR
 */
#define BGGR_BGR888(p, n, div)                                                 \
	STORE_PIXEL(                                                           \
		curr[x] / (div),                                               \
		(prev[x] + curr[x - p] + curr[x + n] + next[x]) / (4 * (div)), \
		(prev[x - p] + prev[x + n] + next[x - p] + next[x + n]) / (4 * (div)))

/*
 * GBG
 * RGR
 * GBG
 */
#define GRBG_BGR888(p, n, div)                     \
	STORE_PIXEL(                               \
		(prev[x] + next[x]) / (2 * (div)), \
		curr[x] / (div),                   \
		(curr[x - p] + curr[x + n]) / (2 * (div)))

/*
 * GRG
 * BGB
 * GRG
 */
#define GBRG_BGR888(p, n, div)                             \
	STORE_PIXEL(                                       \
		(curr[x - p] + curr[x + n]) / (2 * (div)), \
		curr[x] / (div),                           \
		(prev[x] + next[x]) / (2 * (div)))

/*
 * BGB
 * GRG
 * BGB
 */
#define RGGB_BGR888(p, n, div)                                                         \
	STORE_PIXEL(                                                                   \
		(prev[x - p] + prev[x + n] + next[x - p] + next[x + n]) / (4 * (div)), \
		(prev[x] + curr[x - p] + curr[x + n] + next[x]) / (4 * (div)),         \
		curr[x] / (div))

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer8_BGBG_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint8_t)

	for (int x = 0; x < (int)window_.width;) {
		BGGR_BGR888(1, 1, 1)
		GBRG_BGR888(1, 1, 1)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer8_GRGR_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint8_t)

	for (int x = 0; x < (int)window_.width;) {
		GRBG_BGR888(1, 1, 1)
		RGGB_BGR888(1, 1, 1)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10_BGBG_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint16_t)

	for (int x = 0; x < (int)window_.width;) {
		/* divide values by 4 for 10 -> 8 bpp value */
		BGGR_BGR888(1, 1, 4)
		GBRG_BGR888(1, 1, 4)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10_GRGR_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint16_t)

	for (int x = 0; x < (int)window_.width;) {
		/* divide values by 4 for 10 -> 8 bpp value */
		GRBG_BGR888(1, 1, 4)
		RGGB_BGR888(1, 1, 4)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer12_BGBG_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint16_t)

	for (int x = 0; x < (int)window_.width;) {
		/* divide values by 16 for 12 -> 8 bpp value */
		BGGR_BGR888(1, 1, 16)
		GBRG_BGR888(1, 1, 16)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer12_GRGR_BGR888(uint8_t *dst, const uint8_t *src[])
{
	DECLARE_SRC_POINTERS(uint16_t)

	for (int x = 0; x < (int)window_.width;) {
		/* divide values by 16 for 12 -> 8 bpp value */
		GRBG_BGR888(1, 1, 16)
		RGGB_BGR888(1, 1, 16)
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10P_BGBG_BGR888(uint8_t *dst, const uint8_t *src[])
{
	const int widthInBytes = window_.width * 5 / 4;
	const uint8_t *prev = src[0];
	const uint8_t *curr = src[1];
	const uint8_t *next = src[2];

	/*
	 * For the first pixel getting a pixel from the previous column uses
	 * x - 2 to skip the 5th byte with least-significant bits for 4 pixels.
	 * Same for last pixel (uses x + 2) and looking at the next column.
	 */
	for (int x = 0; x < widthInBytes;) {
		/* First pixel */
		BGGR_BGR888(2, 1, 1)
		/* Second pixel BGGR -> GBRG */
		GBRG_BGR888(1, 1, 1)
		/* Same thing for third and fourth pixels */
		BGGR_BGR888(1, 1, 1)
		GBRG_BGR888(1, 2, 1)
		/* Skip 5th src byte with 4 x 2 least-significant-bits */
		x++;
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10P_GRGR_BGR888(uint8_t *dst, const uint8_t *src[])
{
	const int widthInBytes = window_.width * 5 / 4;
	const uint8_t *prev = src[0];
	const uint8_t *curr = src[1];
	const uint8_t *next = src[2];

	for (int x = 0; x < widthInBytes;) {
		/* First pixel */
		GRBG_BGR888(2, 1, 1)
		/* Second pixel GRBG -> RGGB */
		RGGB_BGR888(1, 1, 1)
		/* Same thing for third and fourth pixels */
		GRBG_BGR888(1, 1, 1)
		RGGB_BGR888(1, 2, 1)
		/* Skip 5th src byte with 4 x 2 least-significant-bits */
		x++;
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10P_GBGB_BGR888(uint8_t *dst, const uint8_t *src[])
{
	const int widthInBytes = window_.width * 5 / 4;
	const uint8_t *prev = src[0];
	const uint8_t *curr = src[1];
	const uint8_t *next = src[2];

	for (int x = 0; x < widthInBytes;) {
		/* Even pixel */
		GBRG_BGR888(2, 1, 1)
		/* Odd pixel GBGR -> BGGR */
		BGGR_BGR888(1, 1, 1)
		/* Same thing for next 2 pixels */
		GBRG_BGR888(1, 1, 1)
		BGGR_BGR888(1, 2, 1)
		/* Skip 5th src byte with 4 x 2 least-significant-bits */
		x++;
	}
}

template<bool addAlphaByte, bool ccmEnabled>
void DebayerCpu::debayer10P_RGRG_BGR888(uint8_t *dst, const uint8_t *src[])
{
	const int widthInBytes = window_.width * 5 / 4;
	const uint8_t *prev = src[0];
	const uint8_t *curr = src[1];
	const uint8_t *next = src[2];

	for (int x = 0; x < widthInBytes;) {
		/* Even pixel */
		RGGB_BGR888(2, 1, 1)
		/* Odd pixel RGGB -> GRBG */
		GRBG_BGR888(1, 1, 1)
		/* Same thing for next 2 pixels */
		RGGB_BGR888(1, 1, 1)
		GRBG_BGR888(1, 2, 1)
		/* Skip 5th src byte with 4 x 2 least-significant-bits */
		x++;
	}
}

static bool isStandardBayerOrder(BayerFormat::Order order)
{
	return order == BayerFormat::BGGR || order == BayerFormat::GBRG ||
	       order == BayerFormat::GRBG || order == BayerFormat::RGGB;
}

/*
 * Setup the Debayer object according to the passed in parameters.
 * Return 0 on success, a negative errno value on failure
 * (unsupported parameters).
 */
int DebayerCpu::getInputConfig(PixelFormat inputFormat, DebayerInputConfig &config)
{
	BayerFormat bayerFormat =
		BayerFormat::fromPixelFormat(inputFormat);

	if ((bayerFormat.bitDepth == 8 || bayerFormat.bitDepth == 10 || bayerFormat.bitDepth == 12) &&
	    bayerFormat.packing == BayerFormat::Packing::None &&
	    isStandardBayerOrder(bayerFormat.order)) {
		config.bpp = (bayerFormat.bitDepth + 7) & ~7;
		config.patternSize.width = 2;
		config.patternSize.height = 2;
		config.outputFormats = std::vector<PixelFormat>({ formats::RGB888,
								  formats::XRGB8888,
								  formats::ARGB8888,
								  formats::BGR888,
								  formats::XBGR8888,
								  formats::ABGR8888,
								  formats::NV12,
								  formats::NV21 });
		return 0;
	}

	if (bayerFormat.bitDepth == 10 &&
	    bayerFormat.packing == BayerFormat::Packing::CSI2 &&
	    isStandardBayerOrder(bayerFormat.order)) {
		config.bpp = 10;
		config.patternSize.width = 4; /* 5 bytes per *4* pixels */
		config.patternSize.height = 2;
		config.outputFormats = std::vector<PixelFormat>({ formats::RGB888,
								  formats::XRGB8888,
								  formats::ARGB8888,
								  formats::BGR888,
								  formats::XBGR8888,
								  formats::ABGR8888,
								  formats::NV12,
								  formats::NV21 });
		return 0;
	}

	LOG(Debayer, Info)
		<< "Unsupported input format " << inputFormat.toString();
	return -EINVAL;
}

int DebayerCpu::getOutputConfig(PixelFormat outputFormat, DebayerOutputConfig &config)
{
	config.yuv420 = false;
	config.swapCbCr = false;

	if (outputFormat == formats::NV12 || outputFormat == formats::NV21) {
		/*
		 * The debayer itself produces RGB only; the Y and chroma planes
		 * are generated from the RGB lines by yuvConvertLine().  The
		 * layout is the packed one expected by the Android HAL: a Y
		 * plane of stride * height bytes followed by interleaved chroma.
		 */
		config.bpp = 12;
		config.yuv420 = true;
		config.swapCbCr = outputFormat == formats::NV21;
		return 0;
	}

	if (outputFormat == formats::RGB888 || outputFormat == formats::BGR888) {
		config.bpp = 24;
		return 0;
	}

	if (outputFormat == formats::XRGB8888 || outputFormat == formats::ARGB8888 ||
	    outputFormat == formats::XBGR8888 || outputFormat == formats::ABGR8888) {
		config.bpp = 32;
		return 0;
	}

	LOG(Debayer, Info)
		<< "Unsupported output format " << outputFormat.toString();
	return -EINVAL;
}

/*
 * Check for standard Bayer orders and set xShift_ and swap debayer0/1, so that
 * a single pair of BGGR debayer functions can be used for all 4 standard orders.
 */
int DebayerCpu::setupStandardBayerOrder(BayerFormat::Order order)
{
	switch (order) {
	case BayerFormat::BGGR:
		break;
	case BayerFormat::GBRG:
		xShift_ = 1; /* BGGR -> GBRG */
		break;
	case BayerFormat::GRBG:
		std::swap(debayer0_, debayer1_); /* BGGR -> GRBG */
		break;
	case BayerFormat::RGGB:
		xShift_ = 1; /* BGGR -> GBRG */
		std::swap(debayer0_, debayer1_); /* GBRG -> RGGB */
		break;
	default:
		return -EINVAL;
	}

	return 0;
}

#define SET_DEBAYER_METHODS(method0, method1)                                                                        \
	debayer0_ = addAlphaByte                                                                                     \
			    ? (ccmEnabled ? &DebayerCpu::method0<true, true> : &DebayerCpu::method0<true, false>)    \
			    : (ccmEnabled ? &DebayerCpu::method0<false, true> : &DebayerCpu::method0<false, false>); \
	debayer1_ = addAlphaByte                                                                                     \
			    ? (ccmEnabled ? &DebayerCpu::method1<true, true> : &DebayerCpu::method1<true, false>)    \
			    : (ccmEnabled ? &DebayerCpu::method1<false, true> : &DebayerCpu::method1<false, false>);

int DebayerCpu::setDebayerFunctions(PixelFormat inputFormat,
				    PixelFormat outputFormat,
				    bool ccmEnabled)
{
	BayerFormat bayerFormat =
		BayerFormat::fromPixelFormat(inputFormat);
	bool addAlphaByte = false;

	xShift_ = 0;
	swapRedBlueGains_ = false;

	auto invalidFmt = []() -> int {
		LOG(Debayer, Error) << "Unsupported input output format combination";
		return -EINVAL;
	};

	switch (outputFormat) {
	case formats::XRGB8888:
	case formats::ARGB8888:
		addAlphaByte = true;
		[[fallthrough]];
	case formats::RGB888:
	case formats::NV12:
	case formats::NV21:
		break;
	case formats::XBGR8888:
	case formats::ABGR8888:
		addAlphaByte = true;
		[[fallthrough]];
	case formats::BGR888:
		/* Swap R and B in bayer order to generate BGR888 instead of RGB888 */
		swapRedBlueGains_ = true;

		switch (bayerFormat.order) {
		case BayerFormat::BGGR:
			bayerFormat.order = BayerFormat::RGGB;
			break;
		case BayerFormat::GBRG:
			bayerFormat.order = BayerFormat::GRBG;
			break;
		case BayerFormat::GRBG:
			bayerFormat.order = BayerFormat::GBRG;
			break;
		case BayerFormat::RGGB:
			bayerFormat.order = BayerFormat::BGGR;
			break;
		default:
			return invalidFmt();
		}
		break;
	default:
		return invalidFmt();
	}

	if ((bayerFormat.bitDepth == 8 || bayerFormat.bitDepth == 10 || bayerFormat.bitDepth == 12) &&
	    bayerFormat.packing == BayerFormat::Packing::None &&
	    isStandardBayerOrder(bayerFormat.order)) {
		switch (bayerFormat.bitDepth) {
		case 8:
			SET_DEBAYER_METHODS(debayer8_BGBG_BGR888, debayer8_GRGR_BGR888)
			break;
		case 10:
			SET_DEBAYER_METHODS(debayer10_BGBG_BGR888, debayer10_GRGR_BGR888)
			break;
		case 12:
			SET_DEBAYER_METHODS(debayer12_BGBG_BGR888, debayer12_GRGR_BGR888)
			break;
		}
		setupStandardBayerOrder(bayerFormat.order);
		return 0;
	}

	if (bayerFormat.bitDepth == 10 &&
	    bayerFormat.packing == BayerFormat::Packing::CSI2) {
		switch (bayerFormat.order) {
		case BayerFormat::BGGR:
			SET_DEBAYER_METHODS(debayer10P_BGBG_BGR888, debayer10P_GRGR_BGR888)
			return 0;
		case BayerFormat::GBRG:
			SET_DEBAYER_METHODS(debayer10P_GBGB_BGR888, debayer10P_RGRG_BGR888)
			return 0;
		case BayerFormat::GRBG:
			SET_DEBAYER_METHODS(debayer10P_GRGR_BGR888, debayer10P_BGBG_BGR888)
			return 0;
		case BayerFormat::RGGB:
			SET_DEBAYER_METHODS(debayer10P_RGRG_BGR888, debayer10P_GBGB_BGR888)
			return 0;
		default:
			break;
		}
	}

	return invalidFmt();
}

int DebayerCpu::configure(const StreamConfiguration &inputCfg,
			  const std::vector<std::reference_wrapper<const StreamConfiguration>> &outputCfgs,
			  bool ccmEnabled, bool lscEnabled)
{
	(void)lscEnabled;
	if (getInputConfig(inputCfg.pixelFormat, inputConfig_) != 0)
		return -EINVAL;

	if (stats_->configure(inputCfg) != 0)
		return -EINVAL;

	const Size &statsPatternSize = stats_->patternSize();
	if (inputConfig_.patternSize.width != statsPatternSize.width ||
	    inputConfig_.patternSize.height != statsPatternSize.height) {
		LOG(Debayer, Error)
			<< "mismatching stats and debayer pattern sizes for "
			<< inputCfg.pixelFormat.toString();
		return -EINVAL;
	}

	inputConfig_.stride = inputCfg.stride;

	if (outputCfgs.size() != 1) {
		LOG(Debayer, Error)
			<< "Unsupported number of output streams: "
			<< outputCfgs.size();
		return -EINVAL;
	}

	const StreamConfiguration &outputCfg = outputCfgs[0];
	SizeRange outSizeRange = sizes(inputCfg.pixelFormat, inputCfg.size);
	if (getOutputConfig(outputCfg.pixelFormat, outputConfig_) != 0)
		return -EINVAL;
	std::tie(outputConfig_.stride, outputConfig_.frameSize) =
		strideAndFrameSize(outputCfg.pixelFormat, outputCfg.size);

	if (!outSizeRange.contains(outputCfg.size) || outputConfig_.stride > outputCfg.stride) {
		LOG(Debayer, Error)
			<< "Invalid output size/stride: "
			<< "\n  " << outputCfg.size << " (" << outSizeRange << ")"
			<< "\n  " << outputCfg.stride << " (" << outputConfig_.stride << ")";
		return -EINVAL;
	}

	/*
	 * Output buffers may be allocated with a larger stride than the one
	 * derived from the image width (e.g. gralloc padding on Android). In
	 * that case use the stride of the output configuration instead.
	 */
	if (outputCfg.stride > outputConfig_.stride) {
		outputConfig_.stride = outputCfg.stride;
		outputConfig_.frameSize = outputConfig_.stride * outputCfg.size.height;
		if (outputConfig_.yuv420)
			outputConfig_.frameSize += outputConfig_.stride *
						   ((outputCfg.size.height + 1) / 2);
		LOG(Debayer, Debug) << "Using padded output stride "
				    << outputConfig_.stride;
	}

	int ret = setDebayerFunctions(inputCfg.pixelFormat,
				      outputCfg.pixelFormat,
				      ccmEnabled);
	if (ret != 0)
		return -EINVAL;

	window_.x = ((inputCfg.size.width - outputCfg.size.width) / 2) &
		    ~(inputConfig_.patternSize.width - 1);
	window_.y = ((inputCfg.size.height - outputCfg.size.height) / 2) &
		    ~(inputConfig_.patternSize.height - 1);
	window_.width = outputCfg.size.width;
	window_.height = outputCfg.size.height;

	/*
	 * Set the stats window to the whole processed window. Its coordinates are
	 * relative to the debayered area since debayering passes only the part of
	 * data to be processed to the stats; see SwStatsCpu::setWindow.
	 */
	stats_->setWindow(Rectangle(window_.size()));

	/* pad with patternSize.Width on both left and right side */
	lineBufferPadding_ = inputConfig_.patternSize.width * inputConfig_.bpp / 8;
	lineBufferLength_ = window_.width * inputConfig_.bpp / 8 +
			    2 * lineBufferPadding_;

	/*
	 * Lens shading correction geometry. The gain grid is not known yet (it
	 * arrives through DebayerParams); only the input-format dependent
	 * pieces are set up here so that lscUpdate() only has to copy the grid.
	 */
	{
		BayerFormat bayerFormat =
			BayerFormat::fromPixelFormat(inputCfg.pixelFormat);
		const uint8_t r = 0, g = 1, b = 2; /* channel ids */

		lscPacked_ = bayerFormat.packing == BayerFormat::Packing::CSI2;
		lscDiv_ = lscPacked_ ? 1u : (1u << (bayerFormat.bitDepth - 8));
		lscBytesPerSample_ = lscPacked_ ? 1u : inputConfig_.bpp / 8;
		lscPaddingPx_ = inputConfig_.patternSize.width;
		lscBlocks_ = (window_.width + 15) / 16;

		switch (bayerFormat.order) {
		case BayerFormat::BGGR:
			lscCfa_[0][0] = b; lscCfa_[0][1] = g;
			lscCfa_[1][0] = g; lscCfa_[1][1] = r;
			break;
		case BayerFormat::GBRG:
			lscCfa_[0][0] = g; lscCfa_[0][1] = b;
			lscCfa_[1][0] = r; lscCfa_[1][1] = g;
			break;
		case BayerFormat::GRBG:
			lscCfa_[0][0] = g; lscCfa_[0][1] = r;
			lscCfa_[1][0] = b; lscCfa_[1][1] = g;
			break;
		case BayerFormat::RGGB:
			lscCfa_[0][0] = r; lscCfa_[0][1] = g;
			lscCfa_[1][0] = g; lscCfa_[1][1] = b;
			break;
		default:
			break;
		}

		for (unsigned int i = 0; i < 3; i++) {
			lscNodeV_[i].resize(DebayerParams::kLscMaxWidth);
			lscBlockGains_[i].resize(lscBlocks_);
		}

		/* Off until a valid grid is received through DebayerParams */
		lscActive_ = false;
		lscGrid_.width = 0;
	}

	if (enableInputMemcpy_) {
		for (unsigned int i = 0; i <= inputConfig_.patternSize.height; i++)
			lineBuffers_[i].resize(lineBufferLength_);
	}

	if (outputConfig_.yuv420) {
		for (unsigned int i = 0; i < 2; i++)
			yuvLines_[i].resize(window_.width * 3 + 64);
	}

	for (unsigned int b = 0; b < kNumBands; b++) {
		WorkerScratch &ws = bands_[b];
		for (unsigned int i = 0; i < 3; i++) {
			ws.lscNodeV[i].resize(DebayerParams::kLscMaxWidth);
			ws.lscBlockGains[i].resize(lscBlocks_);
		}
		if (enableInputMemcpy_) {
			for (unsigned int i = 0; i <= inputConfig_.patternSize.height; i++)
				ws.lineBuffers[i].resize(lineBufferLength_);
		}
		if (outputConfig_.yuv420) {
			for (unsigned int i = 0; i < 2; i++)
				ws.yuvLines[i].resize(window_.width * 3 + 64);
		}
		ws.lineBufferIndex = 0;
	}

	eglInW_ = inputCfg.size.width;
	eglInH_ = inputCfg.size.height;
	eglCcmEnabled_ = ccmEnabled;
	{
		BayerFormat bf = BayerFormat::fromPixelFormat(inputCfg.pixelFormat);
		eglEligible_ = (bf.bitDepth == 10 &&
				bf.packing == BayerFormat::Packing::CSI2 &&
				outputConfig_.yuv420);
		eglPhaseX_ = 0;
		eglPhaseY_ = 0;
		switch (bf.order) {
		case BayerFormat::RGGB: eglPhaseX_ = 0; eglPhaseY_ = 0; break;
		case BayerFormat::GRBG: eglPhaseX_ = 1; eglPhaseY_ = 0; break;
		case BayerFormat::GBRG: eglPhaseX_ = 0; eglPhaseY_ = 1; break;
		case BayerFormat::BGGR: eglPhaseX_ = 1; eglPhaseY_ = 1; break;
		default: eglEligible_ = false; break;
		}
	}

	if (inputConfig_.patternSize.height == 2)
		ensureWorkerPool();

	encounteredFrames_ = 0;
	frameProcessTime_ = 0;
	perfCount_ = 0;
	perfTimeNs_ = 0;

	return 0;
}

/*
 * Get width and height at which the bayer-pattern repeats.
 * Return pattern-size or an empty Size for an unsupported inputFormat.
 */
Size DebayerCpu::patternSize(PixelFormat inputFormat)
{
	DebayerCpu::DebayerInputConfig config;

	if (getInputConfig(inputFormat, config) != 0)
		return {};

	return config.patternSize;
}

std::vector<PixelFormat> DebayerCpu::formats(PixelFormat inputFormat)
{
	DebayerCpu::DebayerInputConfig config;

	if (getInputConfig(inputFormat, config) != 0)
		return std::vector<PixelFormat>();

	return config.outputFormats;
}

std::tuple<unsigned int, unsigned int>
DebayerCpu::strideAndFrameSize(const PixelFormat &outputFormat, const Size &size)
{
	DebayerCpu::DebayerOutputConfig config;

	if (getOutputConfig(outputFormat, config) != 0)
		return std::make_tuple(0, 0);

	if (config.yuv420) {
		/*
		 * Match the layout PixelFormatInfo uses for NV12/NV21 (the
		 * Android HAL derives its buffer offsets from it): one
		 * interleaved chroma sample per 2x2 pixels, CbCr pairs never
		 * split across a line, hence the even width.
		 */
		unsigned int stride = (size.width + 1) & ~1u;

		return std::make_tuple(stride, stride * size.height +
						       stride * ((size.height + 1) / 2));
	}

	/* round up to multiple of 8 for 64 bits alignment */
	unsigned int stride = (size.width * config.bpp / 8 + 7) & ~7;

	return std::make_tuple(stride, stride * size.height);
}

void DebayerCpu::lscUpdate(const DebayerParams::LscGrid &grid)
{
	const bool valid = grid.width >= 2 && grid.height >= 2 &&
			   grid.width <= DebayerParams::kLscMaxWidth &&
			   grid.height <= DebayerParams::kLscMaxHeight;
	const bool changed = memcmp(&grid, &lscGrid_, sizeof(grid)) != 0;

	/*
	 * LSC is applied while copying the raw lines, so it needs the input
	 * memcpy path. If copying is disabled the correction cannot be applied
	 * in place without writing to the (possibly uncached) input buffer.
	 */
	if (!valid || !enableInputMemcpy_) {
		if (valid && !enableInputMemcpy_ && changed)
			LOG(Debayer, Warning)
				<< "LSC requested but input copy is disabled, ignoring";
		lscActive_ = false;
		lscGrid_.width = 0;
		return;
	}

	if (changed)
		lscGrid_ = grid;

	lscBlackSample_ = grid.blackLevel * lscDiv_;
	lscWhiteSample_ = 255 * lscDiv_;
	lscActive_ = true;
}

/*
 * Compute the per-16-column block gains for the output row \a rowOff, using
 * the cached grid. The vertical interpolation between the two surrounding
 * grid rows is done once (the node row), then the horizontal interpolation is
 * only evaluated at each block centre; the inner pixel loop reads the block
 * gain directly. This keeps the per-frame cost to ~(gw + blocks) float
 * operations per line instead of one bilinear evaluation per pixel.
 */
void DebayerCpu::lscComputeRowGains(int rowOff)
{
	const unsigned int gw = lscGrid_.width;
	const unsigned int gh = lscGrid_.height;
	const unsigned int width = window_.width;
	const unsigned int height = window_.height;

	unsigned int row = rowOff < 0 ? 0 : static_cast<unsigned int>(rowOff);
	if (row >= height)
		row = height - 1;

	const double fy = (gh <= 1 || height <= 1) ?
				  0.0 : static_cast<double>(row) * (gh - 1) / (height - 1);
	unsigned int y0 = static_cast<unsigned int>(fy);
	if (y0 >= gh)
		y0 = gh - 1;
	const unsigned int y1 = std::min(gh - 1, y0 + 1);
	const float ty = static_cast<float>(fy - y0);

	for (unsigned int x = 0; x < gw; x++) {
		const float w0 = lscGrid_.r[y0 * gw + x];
		const float w1 = lscGrid_.r[y1 * gw + x];
		lscNodeV_[0][x] = w0 + (w1 - w0) * ty;

		const float g0 = lscGrid_.g[y0 * gw + x];
		const float g1 = lscGrid_.g[y1 * gw + x];
		lscNodeV_[1][x] = g0 + (g1 - g0) * ty;

		const float b0 = lscGrid_.b[y0 * gw + x];
		const float b1 = lscGrid_.b[y1 * gw + x];
		lscNodeV_[2][x] = b0 + (b1 - b0) * ty;
	}

	for (unsigned int blk = 0; blk < lscBlocks_; blk++) {
		unsigned int col = blk * 16 + 8;
		if (col >= width)
			col = width - 1;

		const double gxf = (gw <= 1 || width <= 1) ?
					   0.0 : static_cast<double>(col) * (gw - 1) / (width - 1);
		unsigned int x0 = static_cast<unsigned int>(gxf);
		if (x0 >= gw)
			x0 = gw - 1;
		const unsigned int x1 = std::min(gw - 1, x0 + 1);
		const float tx = static_cast<float>(gxf - x0);

		for (unsigned int ch = 0; ch < 3; ch++) {
			float v = lscNodeV_[ch][x0];
			v += (lscNodeV_[ch][x1] - v) * tx;
			v = std::clamp(v, 0.0f, 4.0f);
			lscBlockGains_[ch][blk] =
				static_cast<uint16_t>(v * 256.0f + 0.5f);
		}
	}
}

/*
 * Apply the block gain of the given channel to a single raw sample:
 * out = (val - black) * gain + black, in Q8.8 fixed point, clamped to full
 * scale. The black pedestal is preserved so that both the following stats
 * and the debayer keep the same black level as the uncorrected data.
 */
unsigned int DebayerCpu::lscApply(unsigned int val, unsigned int ch,
				  unsigned int outCol) const
{
	const unsigned int gain = lscBlockGains_[ch][outCol >> 4];
	const int v = static_cast<int>(val) - static_cast<int>(lscBlackSample_);

	if (v <= 0)
		return lscBlackSample_;

	unsigned int out = (static_cast<unsigned int>(v) * gain +
			    (lscBlackSample_ << 8)) >> 8;
	if (out > lscWhiteSample_)
		out = lscWhiteSample_;
	return out;
}

void DebayerCpu::lscScaleLine(uint8_t *dst, const uint8_t *src, int rowOff)
{
	lscComputeRowGains(rowOff);

	const unsigned int width = window_.width;
	const unsigned int padPx = lscPaddingPx_;
	const unsigned int rowParity = (static_cast<unsigned int>(window_.y) + rowOff) & 1;

	auto clampCol = [width](int c) -> unsigned int {
		if (c < 0)
			return 0;
		if (static_cast<unsigned int>(c) >= width)
			return width - 1;
		return static_cast<unsigned int>(c);
	};

	if (lscPacked_) {
		/* 5 bytes hold 4 pixels; byte 4 carries the LSBs, unused downstream */
		const unsigned int bytes = lineBufferLength_;
		for (unsigned int i = 0; i < bytes; i++) {
			const unsigned int w = i % 5;
			if (w == 4) {
				dst[i] = src[i];
				continue;
			}
			const unsigned int s = (i / 5) * 4 + w;
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			dst[i] = static_cast<uint8_t>(lscApply(src[i], ch, col));
		}
		return;
	}

	const unsigned int nSamples = lineBufferLength_ / lscBytesPerSample_;
	if (lscBytesPerSample_ == 2) {
		uint16_t *out = reinterpret_cast<uint16_t *>(dst);
		const uint16_t *in = reinterpret_cast<const uint16_t *>(src);
		for (unsigned int s = 0; s < nSamples; s++) {
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			out[s] = static_cast<uint16_t>(lscApply(in[s], ch, col));
		}
	} else {
		for (unsigned int s = 0; s < nSamples; s++) {
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			dst[s] = static_cast<uint8_t>(lscApply(src[s], ch, col));
		}
	}
}

void DebayerCpu::setupInputMemcpy(const uint8_t *linePointers[])
{
	const unsigned int patternHeight = inputConfig_.patternSize.height;

	if (!enableInputMemcpy_)
		return;

	for (unsigned int i = 0; i < patternHeight; i++) {
		const uint8_t *srcPtr = linePointers[i + 1] - lineBufferPadding_;
		uint8_t *buf = lineBuffers_[i].data();

		if (lscActive_) {
			const int rowOff = (linePointers[i + 1] - processSrc_) /
					   (ptrdiff_t)inputConfig_.stride;
			lscScaleLine(buf, srcPtr, rowOff);
		} else {
			memcpy(buf, srcPtr, lineBufferLength_);
		}
		linePointers[i + 1] = buf + lineBufferPadding_;
	}

	/* Point lineBufferIndex_ to first unused lineBuffer */
	lineBufferIndex_ = patternHeight;
}

void DebayerCpu::shiftLinePointers(const uint8_t *linePointers[], const uint8_t *src)
{
	const unsigned int patternHeight = inputConfig_.patternSize.height;

	for (unsigned int i = 0; i < patternHeight; i++)
		linePointers[i] = linePointers[i + 1];

	linePointers[patternHeight] = src +
				      (patternHeight / 2) * (int)inputConfig_.stride;
}

void DebayerCpu::memcpyNextLine(const uint8_t *linePointers[])
{
	const unsigned int patternHeight = inputConfig_.patternSize.height;

	if (!enableInputMemcpy_)
		return;

	uint8_t *buf = lineBuffers_[lineBufferIndex_].data();

	if (lscActive_) {
		const int rowOff = (linePointers[patternHeight] - processSrc_) /
				   (ptrdiff_t)inputConfig_.stride;
		lscScaleLine(buf, linePointers[patternHeight] - lineBufferPadding_,
			     rowOff);
	} else {
		memcpy(buf, linePointers[patternHeight] - lineBufferPadding_,
		       lineBufferLength_);
	}
	linePointers[patternHeight] = buf + lineBufferPadding_;

	lineBufferIndex_ = (lineBufferIndex_ + 1) % (patternHeight + 1);
}

namespace {

inline uint8_t yuvClamp(int value)
{
	return value < 0 ? 0 : value > 255 ? 255 : value;
}

} /* namespace */

void DebayerCpu::debayerLine(debayerFn fn, uint8_t *dst, const uint8_t *src[],
			     unsigned int y)
{
	if (!outputConfig_.yuv420) {
		(this->*fn)(dst, src);
		return;
	}

	/*
	 * The debayer functions always write 3 bytes (B, G, R) per pixel; for
	 * NV12/NV21 that line is converted to Y and, every second line, to a
	 * row of interleaved chroma samples.
	 */
	uint8_t *line = yuvLines_[y & 1].data();
	(this->*fn)(line, src);
	yuvConvertLine(line, y);
}

void DebayerCpu::yuvConvertLine(const uint8_t *rgb, unsigned int y)
{
	const unsigned int width = window_.width;
	const unsigned int stride = outputConfig_.stride;
	uint8_t *yLine = yuvY_ + y * stride;

	for (unsigned int x = 0; x < width; x++) {
		const int b = rgb[3 * x + 0];
		const int g = rgb[3 * x + 1];
		const int r = rgb[3 * x + 2];

		/* Full range BT.601 */
		yLine[x] = yuvClamp((77 * r + 150 * g + 29 * b + 128) >> 8);
	}

	/* Chroma is shared by 2x2 pixels, combine with the previous line. */
	if (!(y & 1))
		return;

	const uint8_t *prev = yuvLines_[0].data();
	uint8_t *uvLine = yuvUV_ + (y / 2) * stride;

	for (unsigned int x = 0; x < width; x += 2) {
		const int b = (prev[3 * x + 0] + prev[3 * x + 3] +
			       rgb[3 * x + 0] + rgb[3 * x + 3] + 2) / 4;
		const int g = (prev[3 * x + 1] + prev[3 * x + 4] +
			       rgb[3 * x + 1] + rgb[3 * x + 4] + 2) / 4;
		const int r = (prev[3 * x + 2] + prev[3 * x + 5] +
			       rgb[3 * x + 2] + rgb[3 * x + 5] + 2) / 4;

		const uint8_t u = yuvClamp((-43 * r - 85 * g + 128 * b + 128) / 256 + 128);
		const uint8_t v = yuvClamp((128 * r - 107 * g - 21 * b + 128) / 256 + 128);

		if (outputConfig_.swapCbCr) {
			uvLine[x] = v;
			uvLine[x + 1] = u;
		} else {
			uvLine[x] = u;
			uvLine[x + 1] = v;
		}
	}
}

void DebayerCpu::lscComputeRowGainsBand(WorkerScratch &ws, int rowOff) const
{
	const unsigned int gw = lscGrid_.width;
	const unsigned int gh = lscGrid_.height;
	const unsigned int width = window_.width;
	const unsigned int height = window_.height;

	unsigned int row = rowOff < 0 ? 0 : static_cast<unsigned int>(rowOff);
	if (row >= height)
		row = height - 1;

	const double fy = (gh <= 1 || height <= 1) ?
				  0.0 : static_cast<double>(row) * (gh - 1) / (height - 1);
	unsigned int y0 = static_cast<unsigned int>(fy);
	if (y0 >= gh)
		y0 = gh - 1;
	const unsigned int y1 = std::min(gh - 1, y0 + 1);
	const float ty = static_cast<float>(fy - y0);

	for (unsigned int x = 0; x < gw; x++) {
		const float w0 = lscGrid_.r[y0 * gw + x];
		const float w1 = lscGrid_.r[y1 * gw + x];
		ws.lscNodeV[0][x] = w0 + (w1 - w0) * ty;

		const float g0 = lscGrid_.g[y0 * gw + x];
		const float g1 = lscGrid_.g[y1 * gw + x];
		ws.lscNodeV[1][x] = g0 + (g1 - g0) * ty;

		const float b0 = lscGrid_.b[y0 * gw + x];
		const float b1 = lscGrid_.b[y1 * gw + x];
		ws.lscNodeV[2][x] = b0 + (b1 - b0) * ty;
	}

	for (unsigned int blk = 0; blk < lscBlocks_; blk++) {
		unsigned int col = blk * 16 + 8;
		if (col >= width)
			col = width - 1;

		const double gxf = (gw <= 1 || width <= 1) ?
					   0.0 : static_cast<double>(col) * (gw - 1) / (width - 1);
		unsigned int x0 = static_cast<unsigned int>(gxf);
		if (x0 >= gw)
			x0 = gw - 1;
		const unsigned int x1 = std::min(gw - 1, x0 + 1);
		const float tx = static_cast<float>(gxf - x0);

		for (unsigned int ch = 0; ch < 3; ch++) {
			float v = ws.lscNodeV[ch][x0];
			v += (ws.lscNodeV[ch][x1] - v) * tx;
			v = std::clamp(v, 0.0f, 4.0f);
			ws.lscBlockGains[ch][blk] =
				static_cast<uint16_t>(v * 256.0f + 0.5f);
		}
	}
}

void DebayerCpu::lscScaleLineBand(WorkerScratch &ws, uint8_t *dst,
				  const uint8_t *src, int rowOff) const
{
	lscComputeRowGainsBand(ws, rowOff);

	const unsigned int width = window_.width;
	const unsigned int padPx = lscPaddingPx_;
	const unsigned int rowParity = (static_cast<unsigned int>(window_.y) + rowOff) & 1;

	auto applyVal = [&](unsigned int val, unsigned int ch, unsigned int outCol) -> unsigned int {
		const unsigned int gain = ws.lscBlockGains[ch][outCol >> 4];
		const int v = static_cast<int>(val) - static_cast<int>(lscBlackSample_);
		if (v <= 0)
			return lscBlackSample_;
		unsigned int out = (static_cast<unsigned int>(v) * gain +
				    (lscBlackSample_ << 8)) >> 8;
		return out > lscWhiteSample_ ? lscWhiteSample_ : out;
	};
	auto clampCol = [width](int c) -> unsigned int {
		if (c < 0)
			return 0;
		return static_cast<unsigned int>(c) >= width ? width - 1 : static_cast<unsigned int>(c);
	};

	if (lscPacked_) {
		const unsigned int bytes = lineBufferLength_;
		for (unsigned int i = 0; i < bytes; i++) {
			const unsigned int w = i % 5;
			if (w == 4) {
				dst[i] = src[i];
				continue;
			}
			const unsigned int s = (i / 5) * 4 + w;
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			dst[i] = static_cast<uint8_t>(applyVal(src[i], ch, col));
		}
		return;
	}

	const unsigned int nSamples = lineBufferLength_ / lscBytesPerSample_;
	if (lscBytesPerSample_ == 2) {
		uint16_t *out = reinterpret_cast<uint16_t *>(dst);
		const uint16_t *in = reinterpret_cast<const uint16_t *>(src);
		for (unsigned int s = 0; s < nSamples; s++) {
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			out[s] = static_cast<uint16_t>(applyVal(in[s], ch, col));
		}
	} else {
		for (unsigned int s = 0; s < nSamples; s++) {
			const unsigned int ch = lscCfa_[rowParity][s & 1];
			const unsigned int col = clampCol(static_cast<int>(s) - static_cast<int>(padPx));
			dst[s] = static_cast<uint8_t>(applyVal(src[s], ch, col));
		}
	}
}

void DebayerCpu::setupInputMemcpyBand(WorkerScratch &ws,
				      const uint8_t *linePointers[]) const
{
	if (!enableInputMemcpy_)
		return;
	for (unsigned int i = 0; i < 2; i++) {
		const uint8_t *srcPtr = linePointers[i + 1] - lineBufferPadding_;
		uint8_t *buf = ws.lineBuffers[i].data();
		if (lscActive_) {
			const int rowOff = (linePointers[i + 1] - processSrc_) /
					   (ptrdiff_t)inputConfig_.stride;
			lscScaleLineBand(ws, buf, srcPtr, rowOff);
		} else {
			memcpy(buf, srcPtr, lineBufferLength_);
		}
		linePointers[i + 1] = buf + lineBufferPadding_;
	}
	ws.lineBufferIndex = 2;
}

void DebayerCpu::memcpyNextLineBand(WorkerScratch &ws,
				    const uint8_t *linePointers[]) const
{
	if (!enableInputMemcpy_)
		return;
	uint8_t *buf = ws.lineBuffers[ws.lineBufferIndex].data();
	if (lscActive_) {
		const int rowOff = (linePointers[2] - processSrc_) /
				   (ptrdiff_t)inputConfig_.stride;
		lscScaleLineBand(ws, buf, linePointers[2] - lineBufferPadding_, rowOff);
	} else {
		memcpy(buf, linePointers[2] - lineBufferPadding_, lineBufferLength_);
	}
	linePointers[2] = buf + lineBufferPadding_;
	ws.lineBufferIndex = (ws.lineBufferIndex + 1) % 3;
}

void DebayerCpu::yuvConvertLineBand(WorkerScratch &ws, const uint8_t *rgb, unsigned int y)
{
	const unsigned int width = window_.width;
	const unsigned int stride = outputConfig_.stride;
	uint8_t *yLine = yuvY_ + y * stride;

	unsigned int x = 0;
#ifdef LIBCAM_USE_NEON
	const uint8x8_t cR = vdup_n_u8(77);
	const uint8x8_t cG = vdup_n_u8(150);
	const uint8x8_t cB = vdup_n_u8(29);
	const uint16x8_t c128 = vdupq_n_u16(128);
	for (; x + 16 <= width; x += 16) {
		const uint8x16x3_t p = vld3q_u8(rgb + 3 * x);
		uint16x8_t lo = vmlal_u8(vmlal_u8(vmlal_u8(c128, vget_low_u8(p.val[2]), cR),
						  vget_low_u8(p.val[1]), cG),
					 vget_low_u8(p.val[0]), cB);
		uint16x8_t hi = vmlal_u8(vmlal_u8(vmlal_u8(c128, vget_high_u8(p.val[2]), cR),
						  vget_high_u8(p.val[1]), cG),
					 vget_high_u8(p.val[0]), cB);
		uint8x16_t yv = vcombine_u8(vshrn_n_u16(lo, 8), vshrn_n_u16(hi, 8));
		vst1q_u8(yLine + x, yv);
	}
#endif
	for (; x < width; x++) {
		const int b = rgb[3 * x + 0];
		const int g = rgb[3 * x + 1];
		const int r = rgb[3 * x + 2];
		yLine[x] = yuvClamp((77 * r + 150 * g + 29 * b + 128) >> 8);
	}

	if (!(y & 1))
		return;

	const uint8_t *prev = ws.yuvLines[0].data();
	uint8_t *uvLine = yuvUV_ + (y / 2) * stride;
	const bool swap = outputConfig_.swapCbCr;

	x = 0;
#ifdef LIBCAM_USE_NEON
	const int16x8_t uR = vdupq_n_s16(-43);
	const int16x8_t uG = vdupq_n_s16(-85);
	const int16x8_t uB = vdupq_n_s16(128);
	const int16x8_t vR = vdupq_n_s16(128);
	const int16x8_t vG = vdupq_n_s16(-107);
	const int16x8_t vB = vdupq_n_s16(-21);
	const int16x8_t preBias = vdupq_n_s16(127); /* 128*255+127=32767, avoids int16 wrap */
	const int16x8_t bias = vdupq_n_s16(128);
	for (; x + 16 <= width; x += 16) {
		const uint8x16x3_t p0 = vld3q_u8(prev + 3 * x);
		const uint8x16x3_t p1 = vld3q_u8(rgb + 3 * x);
		/* 2x2 horizontal + vertical average per channel (8 pairs) */
		uint16x8_t bSum = vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0]));
		uint16x8_t gSum = vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1]));
		uint16x8_t rSum = vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2]));
		int16x8_t bAvg = vreinterpretq_s16_u16(vrshrq_n_u16(bSum, 2));
		int16x8_t gAvg = vreinterpretq_s16_u16(vrshrq_n_u16(gSum, 2));
		int16x8_t rAvg = vreinterpretq_s16_u16(vrshrq_n_u16(rSum, 2));

		int16x8_t uNum = vmlaq_s16(vmlaq_s16(vmlaq_s16(preBias, rAvg, uR), gAvg, uG), bAvg, uB);
		int16x8_t vNum = vmlaq_s16(vmlaq_s16(vmlaq_s16(preBias, rAvg, vR), gAvg, vG), bAvg, vB);
		/* Match C truncation towards 0 on /256 then +128 clamp [0,255] */
		int16x8_t uRes = vaddq_s16(vshrq_n_s16(vaddq_s16(uNum, vdupq_n_s16(0)), 8), bias);
		int16x8_t vRes = vaddq_s16(vshrq_n_s16(vaddq_s16(vNum, vdupq_n_s16(0)), 8), bias);
		uint8x8x2_t out;
		if (swap) {
			out.val[0] = vqmovun_s16(vRes);
			out.val[1] = vqmovun_s16(uRes);
		} else {
			out.val[0] = vqmovun_s16(uRes);
			out.val[1] = vqmovun_s16(vRes);
		}
		vst2_u8(uvLine + x, out);
	}
#endif
	for (; x < width; x += 2) {
		const int b = (prev[3 * x + 0] + prev[3 * x + 3] +
			       rgb[3 * x + 0] + rgb[3 * x + 3] + 2) / 4;
		const int g = (prev[3 * x + 1] + prev[3 * x + 4] +
			       rgb[3 * x + 1] + rgb[3 * x + 4] + 2) / 4;
		const int r = (prev[3 * x + 2] + prev[3 * x + 5] +
			       rgb[3 * x + 2] + rgb[3 * x + 5] + 2) / 4;

		const uint8_t u = yuvClamp((-43 * r - 85 * g + 128 * b + 128) / 256 + 128);
		const uint8_t v = yuvClamp((128 * r - 107 * g - 21 * b + 128) / 256 + 128);

		if (swap) {
			uvLine[x] = v;
			uvLine[x + 1] = u;
		} else {
			uvLine[x] = u;
			uvLine[x + 1] = v;
		}
	}
}

void DebayerCpu::debayerLineBand(WorkerScratch &ws, debayerFn fn, uint8_t *dst,
				 const uint8_t *src[], unsigned int y)
{
	if (!outputConfig_.yuv420) {
		(this->*fn)(dst, src);
		return;
	}
	uint8_t *line = ws.yuvLines[y & 1].data();
	(this->*fn)(line, src);
	yuvConvertLineBand(ws, line, y);
}

void DebayerCpu::process2Band(unsigned int bandIdx, const uint8_t *baseSrc,
			      uint8_t *baseDst, unsigned int yStart, unsigned int yEnd)
{
	WorkerScratch &ws = bands_[bandIdx];
	const unsigned int inStride = inputConfig_.stride;
	const unsigned int outStride = outputConfig_.stride;
	const unsigned int height = window_.height;
	const bool yuv = outputConfig_.yuv420;
	const bool clampTop = (window_.y == 0 && yStart == 0);
	const bool clampBottom = (window_.y == 0 && yEnd == height);

	const uint8_t *src = baseSrc + yStart * inStride;
	uint8_t *dst = yuv ? nullptr : (baseDst + yStart * outStride);
	const uint8_t *linePointers[3];

	/* [x] becomes [x - 1] after initial shiftLinePointers() call */
	if (clampTop) {
		linePointers[1] = src + inStride;
		linePointers[2] = src;
	} else {
		linePointers[1] = src - inStride;
		linePointers[2] = src;
	}

	setupInputMemcpyBand(ws, linePointers);

	unsigned int loopEnd = clampBottom ? (yEnd - 2) : yEnd;
	for (unsigned int y = yStart; y < loopEnd; y += 2) {
		shiftLinePointers(linePointers, src);
		memcpyNextLineBand(ws, linePointers);
		debayerLineBand(ws, debayer0_, dst, linePointers, y);
		src += inStride;
		if (!yuv)
			dst += outStride;

		shiftLinePointers(linePointers, src);
		memcpyNextLineBand(ws, linePointers);
		debayerLineBand(ws, debayer1_, dst, linePointers, y + 1);
		src += inStride;
		if (!yuv)
			dst += outStride;
	}

	if (clampBottom) {
		shiftLinePointers(linePointers, src);
		memcpyNextLineBand(ws, linePointers);
		debayerLineBand(ws, debayer0_, dst, linePointers, loopEnd);
		src += inStride;
		if (!yuv)
			dst += outStride;

		shiftLinePointers(linePointers, src);
		linePointers[2] = linePointers[0];
		debayerLineBand(ws, debayer1_, dst, linePointers, loopEnd + 1);
	}
}

void DebayerCpu::process2(uint32_t frame, const uint8_t *src, uint8_t *dst)
{
	const unsigned int height = window_.height;
	const unsigned int inStride = inputConfig_.stride;

	/* Adjust src to top left corner of the window */
	src += window_.y * inStride + window_.x * inputConfig_.bpp / 8;
	processSrc_ = src;

	/* Compute horizontal even-aligned bands for 4-core parallel debayer */
	const bool usePool = poolStarted_ && height >= 16;
	unsigned int bandStart[kNumBands] = {};
	unsigned int bandEnd[kNumBands] = {};
	if (usePool) {
		unsigned int chunk = ((height / kNumBands) + 1u) & ~1u;
		for (unsigned int b = 0; b < kNumBands; b++) {
			bandStart[b] = b * chunk;
			bandEnd[b] = (b == kNumBands - 1) ? height : std::min(height, (b + 1) * chunk);
			if (bandStart[b] > height)
				bandStart[b] = height;
		}
		{
			std::lock_guard<std::mutex> lock(poolMutex_);
			poolSrc_ = src;
			poolDst_ = dst;
			poolPending_ = kNumBands - 1;
			for (unsigned int b = 0; b < kNumBands; b++) {
				poolBandStart_[b] = bandStart[b];
				poolBandEnd_[b] = bandEnd[b];
			}
			poolJobSeq_++;
		}
		poolCv_.notify_all();
	}

	/* Run lightweight AWB/AE stats on sampled rows (only every Nth frame internally) */
	if (!lscActive_) {
		const unsigned int statsEnd = (window_.y == 0) ? height : height;
		for (unsigned int y = 0; y < statsEnd; y += 4) {
			const uint8_t *lp[3] = {
				(y == 0 ? src + inStride : src + (y - 1) * inStride),
				src + y * inStride,
				(y + 1 < height ? src + (y + 1) * inStride : src + y * inStride),
			};
			stats_->processLine0(frame, y, lp);
		}
	}

	if (usePool) {
		/* Calling thread executes band 0 concurrently with workers 1..3 */
		if (bandEnd[0] > bandStart[0])
			process2Band(0, src, dst, bandStart[0], bandEnd[0]);

		std::unique_lock<std::mutex> lock(poolMutex_);
		poolDoneCv_.wait(lock, [&]() { return poolPending_ == 0; });
	} else {
		process2Band(0, src, dst, 0, height);
	}
}

void DebayerCpu::process4(uint32_t frame, const uint8_t *src, uint8_t *dst)
{
	/*
	 * This holds pointers to [0] 2-lines-up [1] 1-line-up [2] current-line
	 * [3] 1-line-down [4] 2-lines-down.
	 */
	const uint8_t *linePointers[5];

	/* Adjust src to top left corner of the window */
	src += window_.y * inputConfig_.stride + window_.x * inputConfig_.bpp / 8;
	processSrc_ = src;

	/* [x] becomes [x - 1] after initial shiftLinePointers() call */
	linePointers[1] = src - 2 * inputConfig_.stride;
	linePointers[2] = src - inputConfig_.stride;
	linePointers[3] = src;
	linePointers[4] = src + inputConfig_.stride;

	setupInputMemcpy(linePointers);

	for (unsigned int y = 0; y < window_.height; y += 4) {
		shiftLinePointers(linePointers, src);
		memcpyNextLine(linePointers);
		stats_->processLine0(frame, y, linePointers);
		debayerLine(debayer0_, dst, linePointers, y);
		src += inputConfig_.stride;
		if (!outputConfig_.yuv420)
			dst += outputConfig_.stride;

		shiftLinePointers(linePointers, src);
		memcpyNextLine(linePointers);
		debayerLine(debayer1_, dst, linePointers, y + 1);
		src += inputConfig_.stride;
		if (!outputConfig_.yuv420)
			dst += outputConfig_.stride;

		shiftLinePointers(linePointers, src);
		memcpyNextLine(linePointers);
		stats_->processLine2(frame, y, linePointers);
		debayerLine(debayer2_, dst, linePointers, y + 2);
		src += inputConfig_.stride;
		if (!outputConfig_.yuv420)
			dst += outputConfig_.stride;

		shiftLinePointers(linePointers, src);
		memcpyNextLine(linePointers);
		debayerLine(debayer3_, dst, linePointers, y + 3);
		src += inputConfig_.stride;
		if (!outputConfig_.yuv420)
			dst += outputConfig_.stride;
	}
}

namespace {

inline int64_t timeDiff(timespec &after, timespec &before)
{
	return (after.tv_sec - before.tv_sec) * 1000000000LL +
	       (int64_t)after.tv_nsec - (int64_t)before.tv_nsec;
}

} /* namespace */

void DebayerCpu::process(uint32_t frame, FrameBuffer *input, FrameBuffer *output,
			 DebayerParams params, Rectangle scalerCrop,
			 Rectangle activeCrop, Rectangle activeArea)
{
	timespec frameStartTime;

	frameStartTime = {};
	clock_gettime(CLOCK_MONOTONIC_RAW, &frameStartTime);
	bool measure = true;

	std::vector<DmaSyncer> dmaSyncers;
	for (const FrameBuffer::Plane &plane : input->planes())
		dmaSyncers.emplace_back(plane.fd, DmaSyncer::SyncType::Read);

	for (const FrameBuffer::Plane &plane : output->planes())
		dmaSyncers.emplace_back(plane.fd, DmaSyncer::SyncType::Write);

	green_ = params.green;
	greenCcm_ = params.greenCcm;
	if (swapRedBlueGains_) {
		red_ = params.blue;
		blue_ = params.red;
		redCcm_ = params.blueCcm;
		blueCcm_ = params.redCcm;
		for (unsigned int i = 0; i < 256; i++) {
			std::swap(redCcm_[i].r, redCcm_[i].b);
			std::swap(greenCcm_[i].r, greenCcm_[i].b);
			std::swap(blueCcm_[i].r, blueCcm_[i].b);
		}
	} else {
		red_ = params.red;
		blue_ = params.blue;
		redCcm_ = params.redCcm;
		blueCcm_ = params.blueCcm;
	}
	gammaLut_ = params.gammaLut;

	/*
	 * Map raw-frame coordinates to the full sensor pixel array for the LSC
	 * calibration grid. Cropped modes (for example IMX362 4032x2272 with
	 * analog crop y=376) only cover part of the pixel array; normalising
	 * against the raw frame size alone shifts and compresses the grid and
	 * produces colour shading (visible as a green tint). Binned modes that
	 * still report their binned size as analog crop cover the whole array.
	 */
	if (params.lsc.width > 0 && activeCrop.width && activeCrop.height &&
	    activeArea.width && activeArea.height) {
		const bool fullBinnedCrop =
			activeCrop.x == 0 && activeCrop.y == 0 &&
			activeCrop.width == static_cast<int>(eglInW_) &&
			activeCrop.height == static_cast<int>(eglInH_) &&
			activeCrop.width < activeArea.width &&
			activeCrop.height < activeArea.height;
		if (!fullBinnedCrop) {
			params.lsc.originX =
				static_cast<float>(activeCrop.x - activeArea.x) / activeArea.width;
			params.lsc.originY =
				static_cast<float>(activeCrop.y - activeArea.y) / activeArea.height;
			params.lsc.scaleX =
				static_cast<float>(activeCrop.width) / activeArea.width;
			params.lsc.scaleY =
				static_cast<float>(activeCrop.height) / activeArea.height;
		}
	}

	/*
	 * Enable per-pixel lens shading correction if the IPA provided a grid.
	 * When no grid is configured (lsc.width == 0) lscActive_ stays false
	 * and the raw lines are memcpy'd unchanged, so there is no overhead.
	 */
	lscUpdate(params.lsc);

	/* Copy metadata from the input buffer */
	FrameMetadata &metadata = output->_d()->metadata();
	metadata.status = input->metadata().status;
	metadata.sequence = input->metadata().sequence;
	metadata.timestamp = input->metadata().timestamp;

	MappedFrameBuffer in(input, MappedFrameBuffer::MapFlag::Read);
	MappedFrameBuffer out(output, MappedFrameBuffer::MapFlag::Write);
	if (!in.isValid() || !out.isValid()) {
		LOG(Debayer, Error) << "mmap-ing buffer(s) failed";
		metadata.status = FrameMetadata::FrameError;
		return;
	}

	stats_->startFrame(frame);

	if (outputConfig_.yuv420) {
		yuvY_ = out.planes()[0].data();
		/*
		 * The Android HAL exposes NV12/NV21 as two planes (tight Y
		 * plane followed by the chroma plane), internally allocated
		 * buffers are a single packed plane.
		 */
		if (out.planes().size() > 1)
			yuvUV_ = out.planes()[1].data();
		else
			yuvUV_ = yuvY_ + outputConfig_.stride * window_.height;
	}

	bool gpuDone = false;
	if (eglEligible_ && !egl_.isDisabled()) {
		const bool allowDmabufZc = (output->planes().size() >= 2);
		int outFdY = allowDmabufZc ? output->planes()[0].fd.get() : -1;
		unsigned int outOffY = allowDmabufZc ? output->planes()[0].offset : 0;
		int outFdUV = allowDmabufZc ? output->planes()[1].fd.get() : -1;
		unsigned int outOffUV = allowDmabufZc ? output->planes()[1].offset : 0;

		/*
		 * Use the requested crop region inside the active sensor crop.
		 * At 1x this covers as much of the active crop as the output
		 * aspect ratio allows, rather than the old output-sized centre
		 * window, and at higher zoom ratios it crops around the centre.
		 * The GPU pass scales the result to the configured output size.
		 */
		unsigned int srcX = window_.x;
		unsigned int srcY = window_.y;
		unsigned int srcW = window_.width;
		unsigned int srcH = window_.height;
		if (activeCrop.width > 0 && activeCrop.height > 0 &&
		    scalerCrop.width > 0 && scalerCrop.height > 0) {
			int ax0 = std::max(scalerCrop.x, activeCrop.x);
			int ay0 = std::max(scalerCrop.y, activeCrop.y);
			int ax1 = std::min(static_cast<int>(scalerCrop.x + scalerCrop.width),
					   static_cast<int>(activeCrop.x + activeCrop.width));
			int ay1 = std::min(static_cast<int>(scalerCrop.y + scalerCrop.height),
					   static_cast<int>(activeCrop.y + activeCrop.height));
			if (ax1 > ax0 && ay1 > ay0) {
				/*
				 * activeCrop is expressed in sensor active-array
				 * coordinates while the raw capture frame uses
				 * the sensor output size (e.g. 2x2 binned
				 * 2016x1512 for a 4032x3024 active crop).
				 */
				double scaleX = static_cast<double>(eglInW_) /
						activeCrop.width;
				double scaleY = static_cast<double>(eglInH_) /
						activeCrop.height;
				int ix0 = std::clamp<int>(
					std::lround((ax0 - activeCrop.x) * scaleX),
					0, static_cast<int>(eglInW_));
				int iy0 = std::clamp<int>(
					std::lround((ay0 - activeCrop.y) * scaleY),
					0, static_cast<int>(eglInH_));
				int ix1 = std::clamp<int>(
					std::lround((ax1 - activeCrop.x) * scaleX),
					0, static_cast<int>(eglInW_));
				int iy1 = std::clamp<int>(
					std::lround((ay1 - activeCrop.y) * scaleY),
					0, static_cast<int>(eglInH_));
				if (ix1 <= ix0 || iy1 <= iy0)
					goto crop_done;
				unsigned int ew = static_cast<unsigned int>(ix1 - ix0);
				unsigned int eh = static_cast<unsigned int>(iy1 - iy0);
				double outAspect = static_cast<double>(window_.width) /
						   window_.height;
				unsigned int w = ew;
				unsigned int h = eh;
				if (static_cast<double>(w) / h > outAspect)
					w = static_cast<unsigned int>(
						std::lround(h * outAspect));
				else
					h = static_cast<unsigned int>(
						std::lround(w / outAspect));
				w = std::clamp(w & ~1u, 2u, ew & ~1u);
				h = std::clamp(h & ~1u, 2u, eh & ~1u);

				long sx = ix0 + (static_cast<int>(ew) - static_cast<int>(w)) / 2;
				long sy = iy0 + (static_cast<int>(eh) - static_cast<int>(h)) / 2;
				sx &= ~1L;
				sy &= ~1L;
				long maxX = static_cast<long>(ix1) - w;
				long maxY = static_cast<long>(iy1) - h;
				sx = std::clamp<long>(sx, ix0, maxX);
				sy = std::clamp<long>(sy, iy0, maxY);
				if (sx < ix0)
					sx = ix0;
				if (sy < iy0)
					sy = iy0;
				srcX = static_cast<unsigned int>(sx);
				srcY = static_cast<unsigned int>(sy);
				srcW = w;
				srcH = h;
			}
		}
crop_done:

		gpuDone = egl_.process(in.planes()[0].data(), inputConfig_.stride,
				       eglInW_, eglInH_,
				       srcX, srcY, srcW, srcH,
				       window_.width, window_.height,
				       eglPhaseX_, eglPhaseY_,
				       outputConfig_.swapCbCr,
				       eglCcmEnabled_,
				       swapRedBlueGains_,
				       params,
				       outFdY, outOffY, outFdUV, outOffUV,
				       yuvY_, yuvUV_, outputConfig_.stride, nullptr);
		if (gpuDone) {
			static int dbgGpu = 0;
			if (dbgGpu++ < 4)
				__android_log_print(ANDROID_LOG_INFO, "DBGGPU",
					"out %ux%u+%u+%u y0=%d ymid=%d uv0=%d raw0=%d rawmid=%d",
					window_.width, window_.height, window_.x, window_.y,
					(int)yuvY_[0],
					(int)yuvY_[outputConfig_.stride * (window_.height / 2) + window_.width / 2],
					(int)yuvUV_[0],
					(int)in.planes()[0].data()[0],
					(int)in.planes()[0].data()[inputConfig_.stride * (eglInH_/2) + eglInW_/2]);
			const unsigned int inStride = inputConfig_.stride;
			const uint8_t *src = in.planes()[0].data() +
					     window_.y * inStride +
					     window_.x * inputConfig_.bpp / 8;
			const unsigned int h = window_.height;
			for (unsigned int y = 0; y < h; y += 4) {
				const uint8_t *lp[3] = {
					(y == 0 ? src + inStride : src + (y - 1) * inStride),
					src + y * inStride,
					(y + 1 < h ? src + (y + 1) * inStride : src + y * inStride),
				};
				stats_->processLine0(frame, y, lp);
			}
		}
	}

	if (!gpuDone) {
		if (inputConfig_.patternSize.height == 2)
			process2(frame, in.planes()[0].data(), out.planes()[0].data());
		else
			process4(frame, in.planes()[0].data(), out.planes()[0].data());
	}

	for (unsigned int i = 0; i < metadata.planes().size(); i++)
		metadata.planes()[i].bytesused = out.planes()[i].size();

	dmaSyncers.clear();

	/* Periodic FPS/timing log every 60 frames */
	if (measure && !gpuDone) {
		timespec frameEndTime = {};
		clock_gettime(CLOCK_MONOTONIC_RAW, &frameEndTime);
		perfTimeNs_ += timeDiff(frameEndTime, frameStartTime);
		if (++perfCount_ == 60) {
			const int64_t avgUs = perfTimeNs_ / (1000LL * perfCount_);
			const double fps = avgUs > 0 ? 1e6 / avgUs : 0.0;
#ifdef __ANDROID__
			__android_log_print(ANDROID_LOG_INFO, "DebayerCpu",
					    "4core+NEON %ux%u: avg %lld us/frame (max %.1f fps)",
					    window_.width, window_.height,
					    (long long)avgUs, fps);
#endif
			perfCount_ = 0;
			perfTimeNs_ = 0;
		}
	}

	/*
	 * Buffer ids are currently not used, so pass zeros as its parameter.
	 *
	 * \todo Pass real bufferId once stats buffer passing is changed.
	 */
	stats_->finishFrame(frame, 0);
	outputBufferReady.emit(output);
	inputBufferReady.emit(input);
}

SizeRange DebayerCpu::sizes(PixelFormat inputFormat, const Size &inputSize)
{
	Size patternSize = this->patternSize(inputFormat);
	unsigned int borderHeight = patternSize.height;

	if (patternSize.isNull())
		return {};

	/* No need for top/bottom border with a pattern height of 2 */
	if (patternSize.height == 2)
		borderHeight = 0;

	/*
	 * For debayer interpolation a border is kept around the entire image
	 * and the minimum output size is pattern-height x pattern-width.
	 */
	if (inputSize.width < (3 * patternSize.width) ||
	    inputSize.height < (2 * borderHeight + patternSize.height)) {
		LOG(Debayer, Warning)
			<< "Input format size too small: " << inputSize.toString();
		return {};
	}

	return SizeRange(Size(patternSize.width, patternSize.height),
			 Size((inputSize.width - 2 * patternSize.width) & ~(patternSize.width - 1),
			      (inputSize.height - 2 * borderHeight) & ~(patternSize.height - 1)),
			 patternSize.width, patternSize.height);
}

} /* namespace libcamera */
