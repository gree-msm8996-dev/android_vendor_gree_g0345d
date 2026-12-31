/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright (C) 2020, Google Inc.
 *
 * JPEG Post Processor
 */

#include "post_processor_jpeg.h"

#include <chrono>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>

#include "../camera_device.h"
#include "../camera_metadata.h"
#include "../camera_request.h"
#if defined(OS_CHROMEOS)
#include "encoder_jea.h"
#else /* !defined(OS_CHROMEOS) */
#include "encoder_libjpeg.h"
#endif
#include "exif.h"

#include <libcamera/base/log.h>

#include <libcamera/formats.h>

using namespace libcamera;
using namespace std::chrono_literals;

LOG_DEFINE_CATEGORY(JPEG)

PostProcessorJpeg::PostProcessorJpeg(CameraDevice *const device)
	: cameraDevice_(device)
{
}

int PostProcessorJpeg::configure(const StreamConfiguration &inCfg,
				 const StreamConfiguration &outCfg)
{
	if (outCfg.pixelFormat != formats::MJPEG) {
		LOG(JPEG, Error) << "Output stream pixel format is not JPEG";
		return -EINVAL;
	}

	/*
	 * The encoder produces an image at the input size. Pipelines that can
	 * only provide a single output stream (such as the software ISP) encode
	 * the JPEG from a source stream of a different size, in which case the
	 * resulting JPEG carries the source dimensions.
	 */
	if (inCfg.size != outCfg.size)
		LOG(JPEG, Debug) << "Encoding " << inCfg.size << " as a "
				 << outCfg.size << " JPEG stream";

	streamSize_ = inCfg.size;

	thumbnailer_.configure(inCfg.size, inCfg.pixelFormat, inCfg.stride);

#if defined(OS_CHROMEOS)
	encoder_ = std::make_unique<EncoderJea>();
#else /* !defined(OS_CHROMEOS) */
	encoder_ = std::make_unique<EncoderLibJpeg>();
#endif

	return encoder_->configure(inCfg);
}

void PostProcessorJpeg::generateThumbnail(const FrameBuffer &source,
					  const Size &targetSize,
					  unsigned int quality,
					  std::vector<unsigned char> *thumbnail)
{
	/* Stores the raw scaled-down thumbnail bytes. */
	std::vector<unsigned char> rawThumbnail;

	thumbnailer_.createThumbnail(source, targetSize, &rawThumbnail);

	StreamConfiguration thCfg;
	thCfg.size = targetSize;
	thCfg.pixelFormat = thumbnailer_.pixelFormat();
	int ret = thumbnailEncoder_.configure(thCfg);

	if (!rawThumbnail.empty() && !ret) {
		/*
		 * \todo Avoid value-initialization of all elements of the
		 * vector.
		 */
		thumbnail->resize(rawThumbnail.size());

		/*
		 * Split planes manually as the encoder expects a vector of
		 * planes.
		 *
		 * \todo Pass a vector of planes directly to
		 * Thumbnailer::createThumbnailer above and remove the manual
		 * planes split from here.
		 */
		std::vector<std::span<uint8_t>> thumbnailPlanes;
		const PixelFormatInfo &formatNV12 = PixelFormatInfo::info(formats::NV12);
		size_t yPlaneSize = formatNV12.planeSize(targetSize, 0);
		size_t uvPlaneSize = formatNV12.planeSize(targetSize, 1);
		thumbnailPlanes.push_back({ rawThumbnail.data(), yPlaneSize });
		thumbnailPlanes.push_back({ rawThumbnail.data() + yPlaneSize, uvPlaneSize });

		int jpeg_size = thumbnailEncoder_.encode(thumbnailPlanes,
							 *thumbnail, {}, quality);
		thumbnail->resize(jpeg_size);

		LOG(JPEG, Debug)
			<< "Thumbnail compress returned "
			<< jpeg_size << " bytes";
	}
}

namespace {

class JpegDmaBufSyncGuard
{
public:
	JpegDmaBufSyncGuard(const FrameBuffer &source, const native_handle_t *dest)
		: planes_(source.planes()), dest_(dest)
	{
		syncPlanes(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		syncHandle(dest_, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	}

	~JpegDmaBufSyncGuard()
	{
		syncHandle(dest_, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		syncPlanes(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	}

private:
	void syncPlanes(uint64_t flags)
	{
		int lastFd = -1;
		for (const FrameBuffer::Plane &plane : planes_) {
			int fd = plane.fd.get();
			if (fd < 0 || fd == lastFd)
				continue;
			struct dma_buf_sync sync = { .flags = flags };
			ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
			lastFd = fd;
		}
	}

	static void syncHandle(const native_handle_t *handle, uint64_t flags)
	{
		if (!handle)
			return;
		int lastFd = -1;
		for (int i = 0; i < handle->numFds; ++i) {
			int fd = handle->data[i];
			if (fd < 0 || fd == lastFd)
				continue;
			struct dma_buf_sync sync = { .flags = flags };
			ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
			lastFd = fd;
		}
	}

	std::span<const FrameBuffer::Plane> planes_;
	const native_handle_t *dest_ = nullptr;
};

} /* namespace */

void PostProcessorJpeg::process(Camera3RequestDescriptor::StreamBuffer *streamBuffer)
{
	ASSERT(encoder_);

	const FrameBuffer &source = *streamBuffer->srcBuffer;
	CameraBuffer *destination = streamBuffer->dstBuffer.get();
	JpegDmaBufSyncGuard dmaGuard(source, streamBuffer->ownedBuffer.get());

	ASSERT(destination->numPlanes() == 1);

	const CameraMetadata &requestMetadata = streamBuffer->request->settings_;
	CameraMetadata *resultMetadata = streamBuffer->request->resultMetadata_.get();
	camera_metadata_ro_entry_t entry;
	int ret;

	/* Set EXIF metadata for various tags. */
	Exif exif;
	exif.setMake(cameraDevice_->maker());
	exif.setModel(cameraDevice_->model());

	ret = requestMetadata.getEntry(ANDROID_JPEG_ORIENTATION, &entry);

	uint32_t requestedOrientation = ret ? *entry.data.i32 : 0;
	uint32_t jpegOrientation = requestedOrientation;
	/*
	 * Report/encode the orientation exactly as requested by the camera
	 * client.  The IMX362 raw stream needs 270 degrees clockwise (EXIF
	 * orientation 8) for upright portrait capture; CameraX already
	 * computes 270 from ANDROID_SENSOR_ORIENTATION, so swapping it to 90
	 * made saved photos upside down.
	 */
	LOG(JPEG, Info) << "JPEG orientation requested " << requestedOrientation
			<< " adjusted " << jpegOrientation
			<< " sensor " << cameraDevice_->orientation();
	resultMetadata->addEntry(ANDROID_JPEG_ORIENTATION, jpegOrientation);
	exif.setOrientation(jpegOrientation);

	exif.setSize(streamSize_);
	/*
	 * We set the frame's EXIF timestamp as the time of encode.
	 * Since the precision we need for EXIF timestamp is only one
	 * second, it is good enough.
	 */
	exif.setTimestamp(std::time(nullptr), 0ms);

	ret = resultMetadata->getEntry(ANDROID_SENSOR_EXPOSURE_TIME, &entry);
	exif.setExposureTime(ret ? *entry.data.i64 : 0);
	ret = requestMetadata.getEntry(ANDROID_LENS_APERTURE, &entry);
	if (ret)
		exif.setAperture(*entry.data.f);

	ret = resultMetadata->getEntry(ANDROID_SENSOR_SENSITIVITY, &entry);
	exif.setISO(ret ? *entry.data.i32 : 100);

	ret = resultMetadata->getEntry(ANDROID_FLASH_STATE, &entry);
	if (ret && *entry.data.u8 == ANDROID_FLASH_STATE_FIRED)
		exif.setFlash(Exif::Flash::Fired);
	else if (ret && *entry.data.u8 == ANDROID_FLASH_STATE_READY)
		exif.setFlash(static_cast<Exif::Flash>(0));
	else
		exif.setFlash(Exif::Flash::FlashNotPresent);
	exif.setWhiteBalance(Exif::WhiteBalance::Auto);

	exif.setFocalLength(1.0);

	ret = requestMetadata.getEntry(ANDROID_JPEG_GPS_TIMESTAMP, &entry);
	if (ret) {
		exif.setGPSDateTimestamp(*entry.data.i64);
		resultMetadata->addEntry(ANDROID_JPEG_GPS_TIMESTAMP,
					 *entry.data.i64);
	}

	ret = requestMetadata.getEntry(ANDROID_JPEG_THUMBNAIL_SIZE, &entry);
	if (ret) {
		const int32_t *data = entry.data.i32;
		Size thumbnailSize = { static_cast<uint32_t>(data[0]),
				       static_cast<uint32_t>(data[1]) };

		ret = requestMetadata.getEntry(ANDROID_JPEG_THUMBNAIL_QUALITY, &entry);
		uint8_t quality = ret ? *entry.data.u8 : 95;
		resultMetadata->addEntry(ANDROID_JPEG_THUMBNAIL_QUALITY, quality);

		if (thumbnailSize != Size(0, 0)) {
			std::vector<unsigned char> thumbnail;
			generateThumbnail(source, thumbnailSize, quality, &thumbnail);
			if (!thumbnail.empty())
				exif.setThumbnail(std::move(thumbnail), Exif::Compression::JPEG);
		}

		resultMetadata->addEntry(ANDROID_JPEG_THUMBNAIL_SIZE, data, 2);
	}

	ret = requestMetadata.getEntry(ANDROID_JPEG_GPS_COORDINATES, &entry);
	if (ret) {
		exif.setGPSLocation(entry.data.d);
		resultMetadata->addEntry(ANDROID_JPEG_GPS_COORDINATES,
					 entry.data.d, 3);
	}

	ret = requestMetadata.getEntry(ANDROID_JPEG_GPS_PROCESSING_METHOD, &entry);
	if (ret) {
		std::string method(entry.data.u8, entry.data.u8 + entry.count);
		exif.setGPSMethod(method);
		resultMetadata->addEntry(ANDROID_JPEG_GPS_PROCESSING_METHOD,
					 entry.data.u8, entry.count);
	}

	if (exif.generate() != 0)
		LOG(JPEG, Error) << "Failed to generate valid EXIF data";

	ret = requestMetadata.getEntry(ANDROID_JPEG_QUALITY, &entry);
	const uint8_t quality = ret ? *entry.data.u8 : 95;
	resultMetadata->addEntry(ANDROID_JPEG_QUALITY, quality);

	int jpeg_size = encoder_->encode(streamBuffer, exif.data(), quality);
	if (jpeg_size < 0) {
		LOG(JPEG, Error) << "Failed to encode stream image";
		processComplete.emit(streamBuffer, PostProcessor::Status::Error);
		return;
	}

	LOG(JPEG, Debug) << "Encoded " << jpeg_size << " bytes, blob buffer size "
			 << destination->jpegBufferSize(cameraDevice_->maxJpegBufferSize())
			 << ", plane size " << destination->size(0)
			 << ", trailer offset "
			 << destination->jpegBufferSize(cameraDevice_->maxJpegBufferSize())
				    - sizeof(struct camera3_jpeg_blob);

	/* Fill in the JPEG blob header. */
	uint8_t *resultPtr = destination->plane(0).data()
			   + destination->jpegBufferSize(cameraDevice_->maxJpegBufferSize())
			   - sizeof(struct camera3_jpeg_blob);
	auto *blob = reinterpret_cast<struct camera3_jpeg_blob *>(resultPtr);
	blob->jpeg_blob_id = CAMERA3_JPEG_BLOB_ID;
	blob->jpeg_size = jpeg_size;

	/* Update the JPEG result Metadata. */
	resultMetadata->addEntry(ANDROID_JPEG_SIZE, jpeg_size);
	processComplete.emit(streamBuffer, PostProcessor::Status::Success);
}
