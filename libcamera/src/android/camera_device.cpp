/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright (C) 2019, Google Inc.
 *
 * libcamera Android Camera Device
 */

#include "camera_device.h"
#ifdef __ANDROID__
#include <android/log.h>
#define FRC_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "FullResCap", __VA_ARGS__)
#define FRC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "FullResCap", __VA_ARGS__)
#define AF_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "FastAF", __VA_ARGS__)
#else
#define FRC_LOGI(...) do {} while (0)
#define FRC_LOGE(...) do {} while (0)
#define AF_LOGI(...) do {} while (0)
#endif
#include <libcamera/framebuffer_allocator.h>
#include <libyuv/scale.h>
#include "jpeg/post_processor_jpeg.h"
#include "post_processor.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <set>
#include <span>
#include <poll.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include <libcamera/base/log.h>
#include <libcamera/base/unique_fd.h>
#include <libcamera/base/utils.h>

#include <libcamera/control_ids.h>
#include <libcamera/controls.h>
#include <libcamera/fence.h>
#include <libcamera/formats.h>
#include <libcamera/geometry.h>
#include <libcamera/property_ids.h>

#include "libcamera/internal/mapped_framebuffer.h"

#include "system/graphics.h"

#include "camera_buffer.h"
#include "camera_hal_config.h"
#include "camera_ops.h"
#include "camera_request.h"
#include "flash_led.h"
#include "hal_framebuffer.h"

using namespace libcamera;

LOG_DECLARE_CATEGORY(HAL)

namespace {

/*
 * Check that a buffer handle delivered by the camera service is fully
 * populated. The camera service caches the handles it receives from the
 * framework process and hands the HAL a pointer to that cache slot, so the
 * contents can be stale or cleared if the slot has been released.
 */
bool bufferHandleIsValid(buffer_handle_t handle)
{
	if (!handle || handle->version != static_cast<int>(sizeof(native_handle_t)))
		return false;

	if (handle->numFds < 1 || handle->numFds > 1024)
		return false;

	if (handle->numInts < 0 || handle->numInts > 4096)
		return false;

	for (int i = 0; i < handle->numFds; ++i) {
		struct stat stat = {};

		if (handle->data[i] < 0 || fstat(handle->data[i], &stat) < 0)
			return false;
	}

	return true;
}

/* Compare two buffer handles by the identity of their backing dmabuf. */
bool isSameBuffer(buffer_handle_t handle, buffer_handle_t other)
{
	if (!handle || !other || handle->numFds < 1 || other->numFds < 1)
		return false;

	struct stat stat = {};
	struct stat otherStat = {};

	if (fstat(handle->data[0], &stat) < 0 ||
	    fstat(other->data[0], &otherStat) < 0)
		return false;

	return stat.st_dev == otherStat.st_dev && stat.st_ino == otherStat.st_ino;
}

void deleteBufferHandle(const native_handle_t *handle)
{
	native_handle_close(const_cast<native_handle_t *>(handle));
	native_handle_delete(const_cast<native_handle_t *>(handle));
}

/*
 * CPU cache maintenance for cacheable camera gralloc buffers
 * (MSM_BO_CACHED).  CAMERA/HW_VIDEO_ENCODER buffers are allocated cacheable
 * by minigbm so libcamera's CPU scaling and metering stay fast under memory
 * load; every CPU access must be bracketed with DMA_BUF_IOCTL_SYNC.
 */
void syncDmaBufFd(int fd, uint64_t flags)
{
	if (fd < 0)
		return;
	struct dma_buf_sync sync = { .flags = flags };
	ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
}

void syncDmaBufPlanes(std::span<const FrameBuffer::Plane> planes, uint64_t flags)
{
	int lastFd = -1;
	for (const FrameBuffer::Plane &plane : planes) {
		int fd = plane.fd.get();
		if (fd < 0 || fd == lastFd)
			continue;
		syncDmaBufFd(fd, flags);
		lastFd = fd;
	}
}

void syncDmaBufHandle(const native_handle_t *handle, uint64_t flags)
{
	if (!handle)
		return;
	int lastFd = -1;
	for (int i = 0; i < handle->numFds; ++i) {
		int fd = handle->data[i];
		if (fd < 0 || fd == lastFd)
			continue;
		syncDmaBufFd(fd, flags);
		lastFd = fd;
	}
}

class DmaBufAccessGuard
{
public:
	enum class Kind { Planes, Handle };

	DmaBufAccessGuard(const FrameBuffer *buffer, uint64_t readWriteFlags)
		: kind_(Kind::Planes), planes_(buffer->planes())
	{
		startFlags_ = DMA_BUF_SYNC_START | readWriteFlags;
		endFlags_ = DMA_BUF_SYNC_END | readWriteFlags;
		syncDmaBufPlanes(planes_, startFlags_);
	}

	DmaBufAccessGuard(const native_handle_t *handle, uint64_t readWriteFlags)
		: kind_(Kind::Handle), handle_(handle)
	{
		startFlags_ = DMA_BUF_SYNC_START | readWriteFlags;
		endFlags_ = DMA_BUF_SYNC_END | readWriteFlags;
		syncDmaBufHandle(handle_, startFlags_);
	}

	~DmaBufAccessGuard()
	{
		if (kind_ == Kind::Planes)
			syncDmaBufPlanes(planes_, endFlags_);
		else
			syncDmaBufHandle(handle_, endFlags_);
	}

private:
	Kind kind_;
	std::span<const FrameBuffer::Plane> planes_;
	const native_handle_t *handle_ = nullptr;
	uint64_t startFlags_ = 0;
	uint64_t endFlags_ = 0;
};

/*
 * \struct Camera3StreamConfig
 * \brief Data to store StreamConfiguration associated with camera3_stream(s)
 * \var streams List of the pairs of a stream requested by Android HAL client
 * and CameraStream::Type associated with the stream
 * \var config StreamConfiguration for streams
 */
struct Camera3StreamConfig {
	struct Camera3Stream {
		camera3_stream_t *stream;
		CameraStream::Type type;
	};

	std::vector<Camera3Stream> streams;
	StreamConfiguration config;
};

/*
 * Reorder the configurations so that libcamera::Camera can accept them as much
 * as possible. The sort rule is as follows.
 * 1.) The configuration for NV12 request whose resolution is the largest.
 * 2.) The configuration for JPEG request.
 * 3.) Others. Larger resolutions and different formats are put earlier.
 */
void sortCamera3StreamConfigs(std::vector<Camera3StreamConfig> &unsortedConfigs,
			      const camera3_stream_t *jpegStream)
{
	const Camera3StreamConfig *jpegConfig = nullptr;

	std::map<PixelFormat, std::vector<const Camera3StreamConfig *>> formatToConfigs;
	for (const auto &streamConfig : unsortedConfigs) {
		if (jpegStream && !jpegConfig) {
			const auto &streams = streamConfig.streams;
			if (std::find_if(streams.begin(), streams.end(),
					 [jpegStream](const auto &stream) {
						 return stream.stream == jpegStream;
					 }) != streams.end()) {
				jpegConfig = &streamConfig;
				continue;
			}
		}
		formatToConfigs[streamConfig.config.pixelFormat].push_back(&streamConfig);
	}

	if (jpegStream && !jpegConfig)
		LOG(HAL, Fatal) << "No Camera3StreamConfig is found for JPEG";

	for (auto &fmt : formatToConfigs) {
		auto &streamConfigs = fmt.second;

		/* Sorted by resolution. Smaller is put first. */
		std::sort(streamConfigs.begin(), streamConfigs.end(),
			  [](const auto *streamConfigA, const auto *streamConfigB) {
				  const Size &sizeA = streamConfigA->config.size;
				  const Size &sizeB = streamConfigB->config.size;
				  return sizeA < sizeB;
			  });
	}

	std::vector<Camera3StreamConfig> sortedConfigs;
	sortedConfigs.reserve(unsortedConfigs.size());

	/*
	 * NV12 is the most prioritized format. Put the configuration with NV12
	 * and the largest resolution first.
	 */
	const auto nv12It = formatToConfigs.find(formats::NV12);
	if (nv12It != formatToConfigs.end()) {
		auto &nv12Configs = nv12It->second;
		const Camera3StreamConfig *nv12Largest = nv12Configs.back();

		/*
		 * If JPEG will be created from NV12 and the size is larger than
		 * the largest NV12 configurations, then put the NV12
		 * configuration for JPEG first.
		 */
		if (jpegConfig && jpegConfig->config.pixelFormat == formats::NV12) {
			const Size &nv12SizeForJpeg = jpegConfig->config.size;
			const Size &nv12LargestSize = nv12Largest->config.size;

			if (nv12LargestSize < nv12SizeForJpeg) {
				LOG(HAL, Debug) << "Insert " << jpegConfig->config.toString();
				sortedConfigs.push_back(std::move(*jpegConfig));
				jpegConfig = nullptr;
			}
		}

		LOG(HAL, Debug) << "Insert " << nv12Largest->config.toString();
		sortedConfigs.push_back(*nv12Largest);
		nv12Configs.pop_back();

		if (nv12Configs.empty())
			formatToConfigs.erase(nv12It);
	}

	/* If the configuration for JPEG is there, then put it. */
	if (jpegConfig) {
		LOG(HAL, Debug) << "Insert " << jpegConfig->config.toString();
		sortedConfigs.push_back(std::move(*jpegConfig));
		jpegConfig = nullptr;
	}

	/*
	 * Put configurations with different formats and larger resolutions
	 * earlier.
	 */
	while (!formatToConfigs.empty()) {
		for (auto it = formatToConfigs.begin(); it != formatToConfigs.end();) {
			auto &configs = it->second;
			LOG(HAL, Debug) << "Insert " << configs.back()->config.toString();
			sortedConfigs.push_back(*configs.back());
			configs.pop_back();

			if (configs.empty())
				it = formatToConfigs.erase(it);
			else
				it++;
		}
	}

	ASSERT(sortedConfigs.size() == unsortedConfigs.size());

	unsortedConfigs = sortedConfigs;
}

const char *rotationToString(int rotation)
{
	switch (rotation) {
	case CAMERA3_STREAM_ROTATION_0:
		return "0";
	case CAMERA3_STREAM_ROTATION_90:
		return "90";
	case CAMERA3_STREAM_ROTATION_180:
		return "180";
	case CAMERA3_STREAM_ROTATION_270:
		return "270";
	}
	return "INVALID";
}

const char *directionToString(int stream_type)
{
	switch (stream_type) {
	case CAMERA3_STREAM_OUTPUT:
		return "Output";
	case CAMERA3_STREAM_INPUT:
		return "Input";
	case CAMERA3_STREAM_BIDIRECTIONAL:
		return "Bidirectional";
	default:
		LOG(HAL, Warning) << "Unknown stream type: " << stream_type;
		return "Unknown";
	}
}

#if defined(OS_CHROMEOS)
/*
 * Check whether the crop_rotate_scale_degrees values for all streams in
 * the list are valid according to the Chrome OS camera HAL API.
 */
bool validateCropRotate(const camera3_stream_configuration_t &streamList)
{
	ASSERT(streamList.num_streams > 0);
	const int cropRotateScaleDegrees =
		streamList.streams[0]->crop_rotate_scale_degrees;
	for (unsigned int i = 0; i < streamList.num_streams; ++i) {
		const camera3_stream_t &stream = *streamList.streams[i];

		switch (stream.crop_rotate_scale_degrees) {
		case CAMERA3_STREAM_ROTATION_0:
		case CAMERA3_STREAM_ROTATION_90:
		case CAMERA3_STREAM_ROTATION_270:
			break;

		/* 180° rotation is specified by Chrome OS as invalid. */
		case CAMERA3_STREAM_ROTATION_180:
		default:
			LOG(HAL, Error) << "Invalid crop_rotate_scale_degrees: "
					<< stream.crop_rotate_scale_degrees;
			return false;
		}

		if (cropRotateScaleDegrees != stream.crop_rotate_scale_degrees) {
			LOG(HAL, Error) << "crop_rotate_scale_degrees in all "
					<< "streams are not identical";
			return false;
		}
	}

	return true;
}
#endif

} /* namespace */

/*
 * \class CameraDevice
 *
 * The CameraDevice class wraps a libcamera::Camera instance, and implements
 * the camera3_device_t interface, bridging calls received from the Android
 * camera service to the CameraDevice.
 *
 * The class translates parameters and operations from the Camera HALv3 API to
 * the libcamera API to provide static information for a Camera, create request
 * templates for it, process capture requests and then deliver capture results
 * back to the framework using the designated callbacks.
 */

CameraDevice::CameraDevice(unsigned int id, std::shared_ptr<Camera> camera)
	: id_(id), state_(State::Stopped), camera_(std::move(camera)),
	  facing_(CAMERA_FACING_FRONT), orientation_(0),
	  flashAvailable_(false), opened_(false), torchOn_(false)
{
	camera_->requestCompleted.connect(this, &CameraDevice::requestComplete);

	maker_ = "libcamera";
	model_ = "cameraModel";

	/* \todo Support getting properties on Android */
	std::ifstream fstream("/var/cache/camera/camera.prop");
	if (!fstream.is_open())
		return;

	std::string line;
	while (std::getline(fstream, line)) {
		std::string::size_type delimPos = line.find("=");
		if (delimPos == std::string::npos)
			continue;
		std::string key = line.substr(0, delimPos);
		std::string val = line.substr(delimPos + 1);

		if (!key.compare("ro.product.model"))
			model_ = val;
		else if (!key.compare("ro.product.manufacturer"))
			maker_ = val;
	}
}

CameraDevice::~CameraDevice() = default;

std::unique_ptr<CameraDevice> CameraDevice::create(unsigned int id,
						   std::shared_ptr<Camera> cam)
{
	return std::unique_ptr<CameraDevice>(
		new CameraDevice(id, std::move(cam)));
}

/*
 * Initialize the camera static information retrieved from the
 * Camera::properties or from the cameraConfigData.
 *
 * cameraConfigData is optional for external camera devices and can be
 * nullptr.
 *
 * This function is called before the camera device is opened.
 */
int CameraDevice::initialize(const CameraConfigData *cameraConfigData)
{
	/*
	 * Initialize orientation and facing side of the camera.
	 *
	 * If the libcamera::Camera provides those information as retrieved
	 * from firmware use them, otherwise fallback to values parsed from
	 * the configuration file. If the configuration file is not available
	 * the camera is external so its location and rotation can be safely
	 * defaulted.
	 */
	const ControlList &properties = camera_->properties();

	const auto &location = properties.get(properties::Location);
	int firmwareFacing = -1;

	if (location) {
		switch (*location) {
		case properties::LocationFront:
			firmwareFacing = CAMERA_FACING_FRONT;
			break;
		case properties::LocationBack:
			firmwareFacing = CAMERA_FACING_BACK;
			break;
		case properties::LocationExternal:
			firmwareFacing = CAMERA_FACING_EXTERNAL;
			break;
		}
	}

	/*
	 * The configuration file is authoritative for internal camera facing
	 * and rotation. Some firmware interfaces report every sensor as back
	 * (for example when the DT lacks a per-sensor location), so prefer the
	 * per-camera configuration when it is present.
	 */
	if (cameraConfigData && cameraConfigData->facing != -1) {
		if (firmwareFacing != -1 && firmwareFacing != cameraConfigData->facing) {
			LOG(HAL, Warning)
				<< "Camera location does not match"
				<< " configuration file. Using "
				<< cameraConfigData->facing << " from configuration";
		}
		facing_ = cameraConfigData->facing;
	} else if (firmwareFacing != -1) {
		facing_ = firmwareFacing;
	} else if (cameraConfigData) {
		LOG(HAL, Error)
			<< "Camera facing not in configuration file";
		return -EINVAL;
	} else {
		facing_ = CAMERA_FACING_EXTERNAL;
	}

	/*
	 * The Android orientation metadata specifies its rotation correction
	 * value in clockwise direction whereas libcamera specifies the
	 * rotation property in anticlockwise direction. Read the libcamera's
	 * rotation property (anticlockwise) and compute the corresponding
	 * value for clockwise direction as required by the Android orientation
	 * metadata.
	 */
	const auto &rotation = properties.get(properties::Rotation);
	if (rotation) {
		orientation_ = (360 - *rotation) % 360;
		if (cameraConfigData && cameraConfigData->rotation != -1 &&
		    orientation_ != cameraConfigData->rotation) {
			LOG(HAL, Warning)
				<< "Camera orientation does not match"
				<< " configuration file. Using " << orientation_;
		}
	} else if (cameraConfigData) {
		if (cameraConfigData->rotation == -1) {
			LOG(HAL, Error)
				<< "Camera rotation not in configuration file";
			return -EINVAL;
		}
		orientation_ = cameraConfigData->rotation;
	} else {
		orientation_ = 0;
	}

	flashLedPath_ = cameraConfigData && !cameraConfigData->flashLedPath.empty()
		      ? cameraConfigData->flashLedPath
		      : FlashLed::defaultPath;

	int ret = capabilities_.initialize(camera_, orientation_, facing_,
					   flashLedPath_,
					   cameraConfigData ? cameraConfigData->focalLength : 0.0f,
					   cameraConfigData ? cameraConfigData->sensorWidthMm : 0.0f,
					   cameraConfigData ? cameraConfigData->sensorHeightMm : 0.0f,
					   cameraConfigData ? cameraConfigData->fNumber : 0.0f);
	if (ret)
		return ret;

	flashAvailable_ = capabilities_.flashAvailable();

	return 0;
}

/*
 * Open a camera device. The static information on the camera shall have been
 * initialized with a call to CameraDevice::initialize().
 */
int CameraDevice::open(const hw_module_t *hardwareModule)
{
	int ret = camera_->acquire();
	if (ret) {
		LOG(HAL, Error) << "Failed to acquire the camera";
		return ret;
	}

	{
		MutexLocker stateLock(stateMutex_);
		opened_ = true;
	}

	/*
	 * The camera has a higher priority on the flash unit than torch mode:
	 * turn the torch off if it was on and let the framework know the torch
	 * can no longer be controlled until the camera is closed.
	 */
	if (flashAvailable_) {
		if (torchOn_) {
			FlashLed(flashLedPath_).setTorch(false);
			torchOn_ = false;
		}
		notifyTorchStatus(TORCH_MODE_STATUS_NOT_AVAILABLE);
	}

	/* Initialize the hw_device_t in the instance camera3_module_t. */
	camera3Device_.common.tag = HARDWARE_DEVICE_TAG;
	camera3Device_.common.version = CAMERA_DEVICE_API_VERSION_3_3;
	camera3Device_.common.module = (hw_module_t *)hardwareModule;
	camera3Device_.common.close = hal_dev_close;

	/*
	 * The camera device operations. These actually implement
	 * the Android Camera HALv3 interface.
	 */
	camera3Device_.ops = &hal_dev_ops;
	camera3Device_.priv = this;

	return 0;
}

void CameraDevice::close()
{
	stop();

	camera_->release();

	{
		MutexLocker stateLock(stateMutex_);
		opened_ = false;
	}

	/*
	 * The flash unit is free again: torch mode can be used until the next
	 * open(). It is always off here, as open() disabled it.
	 */
	if (flashAvailable_) {
		torchOn_ = false;
		notifyTorchStatus(TORCH_MODE_STATUS_AVAILABLE_OFF);
	}
}

int CameraDevice::setTorchMode(bool enable)
{
	if (!flashAvailable_)
		return -ENOSYS;

	{
		MutexLocker stateLock(stateMutex_);
		if (opened_)
			return -EBUSY;
	}

	int ret = FlashLed(flashLedPath_).setTorch(enable);
	if (ret) {
		LOG(HAL, Error)
			<< "Failed to " << (enable ? "enable" : "disable")
			<< " torch: " << strerror(-ret);
		return ret;
	}

	torchOn_ = enable;
	notifyTorchStatus(enable ? TORCH_MODE_STATUS_AVAILABLE_ON
				 : TORCH_MODE_STATUS_AVAILABLE_OFF);

	return 0;
}

void CameraDevice::notifyTorchStatus(int status)
{
	if (!moduleCallbacks_ || !moduleCallbacks_->torch_mode_status_change)
		return;

	std::string id = std::to_string(id_);
	moduleCallbacks_->torch_mode_status_change(moduleCallbacks_, id.c_str(),
						   status);
}

bool CameraDevice::shouldFireFlash(const CameraMetadata &settings,
				   bool isStillCapture) const
{
	if (!flashAvailable_)
		return false;

	camera_metadata_ro_entry_t entry;
	uint8_t aeMode = ANDROID_CONTROL_AE_MODE_ON;
	if (settings.getEntry(ANDROID_CONTROL_AE_MODE, &entry))
		aeMode = *entry.data.u8;

	uint8_t flashMode = ANDROID_FLASH_MODE_OFF;
	if (settings.getEntry(ANDROID_FLASH_MODE, &entry))
		flashMode = *entry.data.u8;

	if (aeMode == ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH)
		return isStillCapture;

	if (aeMode == ANDROID_CONTROL_AE_MODE_ON_AUTO_FLASH) {
		const bool dark = autoFlashRequired_;
		return isStillCapture && dark;
	}

	if ((aeMode == ANDROID_CONTROL_AE_MODE_ON ||
	     aeMode == ANDROID_CONTROL_AE_MODE_OFF) &&
	    flashMode == ANDROID_FLASH_MODE_SINGLE)
		return true;

	return false;
}

void CameraDevice::flush()
{
	{
		MutexLocker stateLock(stateMutex_);
		if (state_ != State::Running)
			return;

		state_ = State::Flushing;
	}

	camera_->stop();

	MutexLocker stateLock(stateMutex_);
	state_ = State::Stopped;

	{
		MutexLocker bufferLock(bufferHandlesMutex_);
		bufferHandles_.clear();
	}
}

void CameraDevice::stop()
{
	MutexLocker stateLock(stateMutex_);

	if (flashAvailable_) {
		FlashLed(flashLedPath_).turnOff();
		cameraTorchOn_ = false;
	}

	camera_->stop();

	{
		MutexLocker descriptorsLock(descriptorsMutex_);
		descriptors_ = {};
	}

	streams_.clear();

	{
		MutexLocker bufferLock(bufferHandlesMutex_);
		bufferHandles_.clear();
	}

	state_ = State::Stopped;
}

unsigned int CameraDevice::maxJpegBufferSize() const
{
	return capabilities_.maxJpegBufferSize();
}

void CameraDevice::setCallbacks(const camera3_callback_ops_t *callbacks)
{
	callbacks_ = callbacks;
}

const camera_metadata_t *CameraDevice::getStaticMetadata()
{
	return capabilities_.staticMetadata()->getMetadata();
}

/*
 * Produce a metadata pack to be used as template for a capture request.
 */
const camera_metadata_t *CameraDevice::constructDefaultRequestSettings(int type)
{
	auto it = requestTemplates_.find(type);
	if (it != requestTemplates_.end())
		return it->second->getMetadata();

	/* Use the capture intent matching the requested template type. */
	std::unique_ptr<CameraMetadata> requestTemplate;
	uint8_t captureIntent;
	switch (type) {
	case CAMERA3_TEMPLATE_PREVIEW:
		captureIntent = ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW;
		requestTemplate = capabilities_.requestTemplatePreview();
		break;
	case CAMERA3_TEMPLATE_STILL_CAPTURE:
		/*
		 * Use the preview template for still capture, they only differ
		 * for the torch mode we currently do not support.
		 */
		captureIntent = ANDROID_CONTROL_CAPTURE_INTENT_STILL_CAPTURE;
		requestTemplate = capabilities_.requestTemplateStill();
		break;
	case CAMERA3_TEMPLATE_VIDEO_RECORD:
		captureIntent = ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_RECORD;
		requestTemplate = capabilities_.requestTemplateVideo();
		break;
	case CAMERA3_TEMPLATE_VIDEO_SNAPSHOT:
		captureIntent = ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_SNAPSHOT;
		requestTemplate = capabilities_.requestTemplateVideo();
		break;
	case CAMERA3_TEMPLATE_MANUAL:
		captureIntent = ANDROID_CONTROL_CAPTURE_INTENT_MANUAL;
		requestTemplate = capabilities_.requestTemplateManual();
		break;
	/* \todo Implement templates generation for the remaining use cases. */
	case CAMERA3_TEMPLATE_ZERO_SHUTTER_LAG:
	default:
		LOG(HAL, Error) << "Unsupported template request type: " << type;
		return nullptr;
	}

	if (!requestTemplate || !requestTemplate->isValid()) {
		LOG(HAL, Error) << "Failed to construct request template";
		return nullptr;
	}

	requestTemplate->updateEntry(ANDROID_CONTROL_CAPTURE_INTENT,
				     captureIntent);

	requestTemplates_[type] = std::move(requestTemplate);
	return requestTemplates_[type]->getMetadata();
}

/*
 * Inspect the stream_list to produce a list of StreamConfiguration to
 * be use to configure the Camera.
 */
int CameraDevice::configureStreams(camera3_stream_configuration_t *stream_list)
{
	/* Before any configuration attempt, stop the camera. */
	stop();

	if (stream_list->num_streams == 0) {
		LOG(HAL, Error) << "No streams in configuration";
		return -EINVAL;
	}

#if defined(OS_CHROMEOS)
	if (!validateCropRotate(*stream_list))
		return -EINVAL;
#endif

	/*
	 * Generate an empty configuration, and construct a StreamConfiguration
	 * for each camera3_stream to add to it.
	 */
	std::unique_ptr<CameraConfiguration> config = camera_->generateConfiguration();
	if (!config) {
		LOG(HAL, Error) << "Failed to generate camera configuration";
		return -EINVAL;
	}

	/*
	 * Clear and remove any existing configuration from previous calls, and
	 * ensure the required entries are available without further
	 * reallocation.
	 */
	fullResJpegStream_ = nullptr;
	fullResJpegSize_ = {};
	previewLetterboxStream_ = nullptr;
	previewLetterboxContent_ = {};
	streams_.clear();
	streams_.reserve(stream_list->num_streams);

	std::vector<Camera3StreamConfig> streamConfigs;
	streamConfigs.reserve(stream_list->num_streams);

	/* First handle all non-MJPEG streams. */
	camera3_stream_t *jpegStream = nullptr;
	for (unsigned int i = 0; i < stream_list->num_streams; ++i) {
		camera3_stream_t *stream = stream_list->streams[i];
		Size size(stream->width, stream->height);

		PixelFormat format = capabilities_.toPixelFormat(stream->format);

		LOG(HAL, Info) << "Stream #" << i
			       << " ptr=" << static_cast<const void *>(stream)
			       << ", direction: " << directionToString(stream->stream_type)
			       << ", width: " << stream->width
			       << ", height: " << stream->height
			       << ", format: " << utils::hex(stream->format)
			       << ", usage: " << utils::hex(stream->usage)
			       << ", maxBuffers: " << stream->max_buffers
			       << ", rotation: " << rotationToString(stream->rotation)
#if defined(OS_CHROMEOS)
			       << ", crop_rotate_scale_degrees: "
			       << rotationToString(stream->crop_rotate_scale_degrees)
#endif
			       << " (" << format << ")";

		if (!format.isValid())
			return -EINVAL;

		/* \todo Support rotation. */
		if (stream->rotation != CAMERA3_STREAM_ROTATION_0) {
			LOG(HAL, Error) << "Rotation is not supported";
			return -EINVAL;
		}
#if defined(OS_CHROMEOS)
		if (stream->crop_rotate_scale_degrees != CAMERA3_STREAM_ROTATION_0) {
			LOG(HAL, Error) << "Rotation is not supported";
			return -EINVAL;
		}
#endif

		/* Defer handling of MJPEG streams until all others are known. */
		if (stream->format == HAL_PIXEL_FORMAT_BLOB) {
			if (jpegStream) {
				LOG(HAL, Error)
					<< "Multiple JPEG streams are not supported";
				return -EINVAL;
			}

			jpegStream = stream;
			continue;
		}

		/*
		 * While gralloc usage flags are supposed to report usage
		 * patterns to select a suitable buffer allocation strategy, in
		 * practice they're also used to make other decisions, such as
		 * selecting the actual format for the IMPLEMENTATION_DEFINED
		 * HAL pixel format. To avoid issues, we thus have to set the
		 * GRALLOC_USAGE_HW_CAMERA_WRITE flag unconditionally, even for
		 * streams that will be produced in software.
		 */
		stream->usage |= GRALLOC_USAGE_HW_CAMERA_WRITE;

		/*
		 * If a CameraStream with the same size and format as the
		 * current stream has already been requested, associate the two.
		 */
		auto iter = std::find_if(
			streamConfigs.begin(), streamConfigs.end(),
			[&size, &format](const Camera3StreamConfig &streamConfig) {
				return streamConfig.config.size == size &&
				       streamConfig.config.pixelFormat == format;
			});
		if (iter != streamConfigs.end()) {
			/* Add usage to copy the buffer in streams[0] to stream. */
			iter->streams[0].stream->usage |= GRALLOC_USAGE_SW_READ_OFTEN;
			stream->usage |= GRALLOC_USAGE_SW_WRITE_OFTEN;
			iter->streams.push_back({ stream, CameraStream::Type::Mapped });
			continue;
		}

		Camera3StreamConfig streamConfig;
		streamConfig.streams = { { stream, CameraStream::Type::Direct } };
		streamConfig.config.size = size;
		streamConfig.config.pixelFormat = format;
		streamConfigs.push_back(std::move(streamConfig));
	}

	/*
	 * Some pipeline handlers (e.g. SimplePipelineHandler with SoftwareIsp)
	 * support only a single output stream. If multiple non-JPEG streams
	 * with different sizes/formats were requested (e.g. Preview + Video),
	 * probe whether libcamera accepts them together. If not, collapse all
	 * non-JPEG streams onto the single largest stream as Direct and mark
	 * the rest as Mapped so PostProcessorYuv produces them.
	 */
	if (streamConfigs.size() > 1) {
		bool multiStreamOk = false;
		std::unique_ptr<CameraConfiguration> probe =
			camera_->generateConfiguration();
		if (probe) {
			for (const Camera3StreamConfig &cfg : streamConfigs)
				probe->addConfiguration(cfg.config);
			const CameraConfiguration::Status st = probe->validate();
			multiStreamOk = (st == CameraConfiguration::Valid &&
					 probe->size() == streamConfigs.size());
			if (!multiStreamOk && st == CameraConfiguration::Adjusted &&
			    probe->size() == streamConfigs.size()) {
				multiStreamOk = true;
				for (size_t i = 0; i < streamConfigs.size(); ++i) {
					if ((*probe)[i].size != streamConfigs[i].config.size ||
					    (*probe)[i].pixelFormat != streamConfigs[i].config.pixelFormat) {
						multiStreamOk = false;
						break;
					}
				}
			}
		}

		if (!multiStreamOk) {
			size_t bestIdx = 0;
			uint64_t bestArea = 0;
			for (size_t i = 0; i < streamConfigs.size(); ++i) {
				const Size &sz = streamConfigs[i].config.size;
				const uint64_t area = static_cast<uint64_t>(sz.width) * sz.height;
				if (area > bestArea) {
					bestArea = area;
					bestIdx = i;
				}
			}

			Camera3StreamConfig collapsed = std::move(streamConfigs[bestIdx]);
			collapsed.streams[0].stream->usage |= GRALLOC_USAGE_SW_READ_OFTEN;

			for (size_t i = 0; i < streamConfigs.size(); ++i) {
				if (i == bestIdx)
					continue;
				for (auto &entry : streamConfigs[i].streams) {
					entry.stream->usage |= GRALLOC_USAGE_SW_WRITE_OFTEN;
					collapsed.streams.push_back(
						{ entry.stream, CameraStream::Type::Mapped });
					LOG(HAL, Info)
						<< "Single-stream pipeline: mapping "
						<< entry.stream->width << "x"
						<< entry.stream->height
						<< " stream onto Direct "
						<< collapsed.config.size;
				}
			}

			streamConfigs.clear();
			streamConfigs.push_back(std::move(collapsed));
		}
	}

	/* Now handle the MJPEG streams, adding a new stream if required. */
	if (jpegStream) {
		CameraStream::Type type;
		int index = -1;

		/* Search for a compatible stream in the non-JPEG ones. */
		for (size_t i = 0; i < streamConfigs.size(); ++i) {
			Camera3StreamConfig &streamConfig = streamConfigs[i];
			const auto &cfg = streamConfig.config;

			/*
			 * \todo The PixelFormat must also be compatible with
			 * the encoder.
			 */
			if (cfg.size.width != jpegStream->width ||
			    cfg.size.height != jpegStream->height)
				continue;

			LOG(HAL, Info)
				<< "Android JPEG stream mapped to libcamera stream " << i;

			type = CameraStream::Type::Mapped;
			index = i;

			/*
			 * The source stream will be read by software to
			 * produce the JPEG stream.
			 */
			camera3_stream_t *stream = streamConfig.streams[0].stream;
			stream->usage |= GRALLOC_USAGE_SW_READ_OFTEN;
			break;
		}

		/*
		 * Without a compatible match for JPEG encoding we normally
		 * introduce a new stream to satisfy the request requirements.
		 * Some pipeline handlers (e.g. those using the software ISP)
		 * support a single output stream only, so probe whether the
		 * additional stream can be validated. If not, encode the JPEG
		 * from the largest existing stream that doesn't exceed the
		 * JPEG size. The encoder produces an image at the source size,
		 * and a source larger than the JPEG could overflow the JPEG
		 * buffer.
		 */
		if (index < 0) {
			bool useInternalStream = true;

			std::unique_ptr<CameraConfiguration> probe =
				camera_->generateConfiguration();
			if (probe) {
				for (const Camera3StreamConfig &cfg : streamConfigs)
					probe->addConfiguration(cfg.config);

				StreamConfiguration internalCfg;
				internalCfg.size.width = jpegStream->width;
				internalCfg.size.height = jpegStream->height;
				internalCfg.pixelFormat = formats::NV12;
				probe->addConfiguration(internalCfg);

				useInternalStream =
					probe->validate() == CameraConfiguration::Valid;
			}

			if (useInternalStream) {
				/*
				 * \todo The pixelFormat should be a 'best-fit' choice
				 * and may require a validation cycle. This is not yet
				 * handled, and should be considered as part of any
				 * stream configuration reworks.
				 */
				Camera3StreamConfig streamConfig;
				streamConfig.config.size.width = jpegStream->width;
				streamConfig.config.size.height = jpegStream->height;
				streamConfig.config.pixelFormat = formats::NV12;
				streamConfigs.push_back(std::move(streamConfig));

				LOG(HAL, Info) << "Adding " << streamConfig.config.toString()
					       << " for MJPEG support";

				type = CameraStream::Type::Internal;
				index = streamConfigs.size() - 1;
			} else {
				const uint64_t jpegArea =
					static_cast<uint64_t>(jpegStream->width) *
					jpegStream->height;
				uint64_t bestArea = 0;

				for (size_t i = 0; i < streamConfigs.size(); ++i) {
					const Size &size = streamConfigs[i].config.size;
					const uint64_t area =
						static_cast<uint64_t>(size.width) * size.height;

					if (area > jpegArea || area <= bestArea)
						continue;

					bestArea = area;
					index = i;
				}

				if (bestArea == 0) {
					LOG(HAL, Error)
						<< "No stream can provide the JPEG image";
					return -EINVAL;
				}

				const Size &mappedSize = streamConfigs[index].config.size;
				if (jpegStream->width > mappedSize.width ||
				    jpegStream->height > mappedSize.height) {
					fullResJpegStream_ = jpegStream;
					fullResJpegSize_ = Size(jpegStream->width,
								jpegStream->height);
					LOG(HAL, Info)
						<< "Enabled on-demand full-res JPEG capture: "
						<< fullResJpegSize_ << " (preview "
						<< mappedSize << ")";
				}
				LOG(HAL, Info)
					<< "Android JPEG stream mapped to libcamera stream "
					<< index << " for MJPEG support";

				type = CameraStream::Type::Mapped;
				camera3_stream_t *stream =
					streamConfigs[index].streams[0].stream;
				stream->usage |= GRALLOC_USAGE_SW_READ_OFTEN;
			}
		}

		/* The JPEG stream will be produced by software. */
		jpegStream->usage |= GRALLOC_USAGE_SW_WRITE_OFTEN;

		streamConfigs[index].streams.push_back({ jpegStream, type });
	}

	/*
	 * Photo mode asks for a full-resolution 16:9 (or other aspect ratio)
	 * JPEG while the only libcamera preview stream remains the sensor's
	 * full 4:3 frame. The HAL later crops the full-res still capture to the
	 * JPEG aspect ratio, so show the same framing in the live preview by
	 * masking the unused sides of the Direct preview buffer to black.
	 */
	if (jpegStream && streamConfigs.size() == 1 &&
	    !streamConfigs[0].streams.empty() &&
	    streamConfigs[0].streams[0].type == CameraStream::Type::Direct &&
	    streamConfigs[0].streams[0].stream != jpegStream) {
		camera3_stream_t *preview = streamConfigs[0].streams[0].stream;
		const uint32_t pw = preview->width;
		const uint32_t ph = preview->height;
		const uint64_t jw = jpegStream->width;
		const uint64_t jh = jpegStream->height;
		const uint64_t previewAspect = static_cast<uint64_t>(pw) * jh;
		const uint64_t jpegAspect = jw * ph;

		Rectangle content(0, 0, pw & ~1u, ph & ~1u);
		if (previewAspect < jpegAspect) {
			/* JPEG is wider (e.g. 16:9 vs 4:3 preview): bars top/bottom. */
			uint32_t contentH = static_cast<uint32_t>(
				(static_cast<uint64_t>(pw) * jh + jw / 2) / jw) & ~1u;
			contentH = std::clamp(contentH, 2u, ph & ~1u);
			uint32_t top = ((ph - contentH) / 2) & ~1u;
			content = Rectangle(0, top, pw & ~1u, contentH);
		} else if (previewAspect > jpegAspect) {
			/* JPEG is narrower (e.g. 1:1 vs 4:3 preview): bars left/right. */
			uint32_t contentW = static_cast<uint32_t>(
				(static_cast<uint64_t>(ph) * jw + jh / 2) / jh) & ~1u;
			contentW = std::clamp(contentW, 2u, pw & ~1u);
			uint32_t left = ((pw - contentW) / 2) & ~1u;
			content = Rectangle(left, 0, contentW, ph & ~1u);
		}

		if (content.x != 0 || content.y != 0 ||
		    content.width != (pw & ~1u) ||
		    content.height != (ph & ~1u)) {
			previewLetterboxStream_ = preview;
			previewLetterboxContent_ = content;
			LOG(HAL, Info) << "Photo preview letterbox: " << pw << "x"
				       << ph << " -> content "
				       << content.toString()
				       << " for JPEG " << jw << "x" << jh;
		}
	}

	sortCamera3StreamConfigs(streamConfigs, jpegStream);
	for (const auto &streamConfig : streamConfigs) {
		config->addConfiguration(streamConfig.config);

		CameraStream *sourceStream = nullptr;
		for (auto &stream : streamConfig.streams) {
			streams_.emplace_back(this, config.get(), stream.type,
					      stream.stream, sourceStream,
					      config->size() - 1);
			stream.stream->priv = static_cast<void *>(&streams_.back());

			/*
			 * The streamConfig.streams vector contains as its first
			 * element a Direct (or Internal) stream, and then an
			 * optional set of Mapped streams derived from the
			 * Direct stream. Cache the Direct stream pointer, to
			 * be used when constructing the subsequent mapped
			 * streams.
			 */
			if (stream.type == CameraStream::Type::Direct)
				sourceStream = &streams_.back();
		}
	}

	switch (config->validate()) {
	case CameraConfiguration::Valid:
		break;
	case CameraConfiguration::Adjusted: {
		/*
		 * Adjustments that leave the stream sizes and formats untouched
		 * (for instance buffer counts or default colour spaces) are
		 * internal to libcamera and compatible with the Android streams.
		 * Any other change would alter what the framework has requested.
		 */
		bool compatible = config->size() == streamConfigs.size();

		for (unsigned int i = 0; compatible && i < streamConfigs.size(); ++i) {
			const StreamConfiguration &cfg = (*config)[i];
			const StreamConfiguration &requested = streamConfigs[i].config;

			compatible = cfg.size == requested.size &&
				     cfg.pixelFormat == requested.pixelFormat;
		}

		if (compatible) {
			LOG(HAL, Info)
				<< "Camera configuration adjusted internally";

			break;
		}

		LOG(HAL, Info) << "Camera configuration adjusted";

		for (const StreamConfiguration &cfg : *config)
			LOG(HAL, Info) << " - " << cfg.toString();

		return -EINVAL;
	}
	case CameraConfiguration::Invalid:
		LOG(HAL, Info) << "Camera configuration invalid";
		return -EINVAL;
	}

	/*
	 * The buffers for Direct streams are allocated by the Android gralloc
	 * allocator, which may pad the rows of YUV buffers. The cros_gralloc
	 * (minigbm) allocator in use on this platform aligns NV12 strides to
	 * 128 pixels, so match that stride here, before the configuration is
	 * applied, to have the software ISP produce frames with the layout the
	 * framework's buffers actually use.
	 */
	for (unsigned int i = 0; i < config->size() && i < streamConfigs.size(); ++i) {
		StreamConfiguration &cfg = (*config)[i];

		if (cfg.pixelFormat != formats::NV12 ||
		    streamConfigs[i].streams[0].type != CameraStream::Type::Direct)
			continue;

		const unsigned int stride = utils::alignUp(cfg.size.width, 128);
		LOG(HAL, Info) << "Using buffer stride " << stride << " for "
			       << cfg.toString();
		cfg.stride = stride;
	}

	/*
	 * Once the CameraConfiguration has been adjusted/validated
	 * it can be applied to the camera.
	 */
	int ret = camera_->configure(config.get());
	if (ret) {
		LOG(HAL, Error) << "Failed to configure camera '"
				<< camera_->id() << "'";
		return ret;
	}

	/*
	 * Configure the HAL CameraStream instances using the associated
	 * StreamConfiguration and set the number of required buffers in
	 * the Android camera3_stream_t.
	 */
	for (CameraStream &cameraStream : streams_) {
		ret = cameraStream.configure();
		if (ret) {
			LOG(HAL, Error) << "Failed to configure camera stream";
			return ret;
		}
	}

	config_ = std::move(config);
	return 0;
}

std::shared_ptr<const native_handle_t>
CameraDevice::acquireBufferHandle(buffer_handle_t slot)
{
	if (!slot)
		return nullptr;

	{
		MutexLocker lock(bufferHandlesMutex_);

		auto it = bufferHandles_.find(slot);
		if (it != bufferHandles_.end() &&
		    isSameBuffer(it->second.get(), slot))
			return it->second;
	}

	/*
	 * The camera service hands the HAL pointers to its own cache of the
	 * buffer handles received from the framework process, and the mapper
	 * used on this platform doesn't import (retain) them. The slot is
	 * therefore backed by memory that lives only as long as the camera
	 * service cache entry, which is not guaranteed to cover the whole
	 * request lifetime. Duplicate the handle, including its dmabuf file
	 * descriptors, and use the HAL-owned copy for the request.
	 */
	if (!bufferHandleIsValid(slot)) {
		LOG(HAL, Error) << "Invalid buffer handle from camera service: "
				<< static_cast<const void *>(slot)
				<< " version=" << slot->version
				<< " numFds=" << slot->numFds
				<< " numInts=" << slot->numInts;
		return nullptr;
	}

	native_handle_t *clone = native_handle_clone(slot);
	if (!clone) {
		LOG(HAL, Error) << "Failed to clone buffer handle: "
				<< strerror(errno);
		return nullptr;
	}

	std::shared_ptr<const native_handle_t> handle(clone, deleteBufferHandle);

	LOG(HAL, Debug) << "Cloned buffer handle: slot="
			<< static_cast<const void *>(slot)
			<< " handle=" << static_cast<const void *>(clone)
			<< " numFds=" << clone->numFds
			<< " numInts=" << clone->numInts
			<< " fd0=" << (clone->numFds > 0 ? clone->data[0] : -1);

	MutexLocker lock(bufferHandlesMutex_);
	bufferHandles_[slot] = handle;

	return handle;
}

std::unique_ptr<HALFrameBuffer>
CameraDevice::createFrameBuffer(const buffer_handle_t camera3buffer,
				PixelFormat pixelFormat, const Size &size)
{
	CameraBuffer buf(camera3buffer, pixelFormat, size, PROT_READ);
	if (!buf.isValid()) {
		LOG(HAL, Error) << "Failed to create CameraBuffer";
		return nullptr;
	}

	std::vector<FrameBuffer::Plane> planes(buf.numPlanes());
	for (size_t i = 0; i < buf.numPlanes(); ++i) {
		SharedFD fd{ camera3buffer->data[i] };
		if (!fd.isValid()) {
			LOG(HAL, Fatal) << "No valid fd";
			return nullptr;
		}

		planes[i].fd = fd;
		planes[i].offset = buf.offset(i);
		planes[i].length = buf.size(i);
	}

	return std::make_unique<HALFrameBuffer>(planes, camera3buffer);
}


Rectangle CameraDevice::getScalerCrop(const CameraMetadata &settings) const
{
	/*
	 * Translate the Android zoom ratio into a centred ScalerCrop rectangle
	 * expressed in sensor active-array coordinates. The HAL advertises
	 * native CONTROL_ZOOM_RATIO support, so the camera framework converts
	 * legacy crop-based requests into a zoom ratio and gives the HAL the
	 * full active array as the base crop.
	 */
	Rectangle activeArea{ 0, 0, 4032, 3024 };
	const ControlList &cameraProperties = camera_->properties();
	const auto activeAreas = cameraProperties.get(properties::PixelArrayActiveAreas);
	if (activeAreas && !activeAreas->empty())
		activeArea = (*activeAreas)[0];

	camera_metadata_ro_entry_t entry;
	float zoomRatio = 1.0f;
	if (settings.getEntry(ANDROID_CONTROL_ZOOM_RATIO, &entry) && entry.count > 0)
		zoomRatio = std::clamp(entry.data.f[0], 1.0f, 4.0f);

	unsigned int cropWidth = activeArea.width;
	unsigned int cropHeight = activeArea.height;
	if (zoomRatio > 1.0f) {
		cropWidth = std::max(2u, static_cast<unsigned int>(
			std::lround(activeArea.width / zoomRatio))) & ~1u;
		cropHeight = std::max(2u, static_cast<unsigned int>(
			std::lround(activeArea.height / zoomRatio))) & ~1u;
	}
	return Rectangle{
		activeArea.x + static_cast<int>((activeArea.width - cropWidth) / 2),
		activeArea.y + static_cast<int>((activeArea.height - cropHeight) / 2),
		cropWidth, cropHeight
	};
}

int CameraDevice::processControls(Camera3RequestDescriptor *descriptor)
{
	const CameraMetadata &settings = descriptor->settings_;
	if (!settings.isValid())
		return 0;

	/* Translate the Android request settings to libcamera controls. */
	ControlList &controls = descriptor->request_->controls();
	camera_metadata_ro_entry_t entry;
	controls.set(controls::ScalerCrop, getScalerCrop(settings));

	/*
	 * Map the requested AE target frame-rate range to the sensor frame
	 * duration limits.  The simple pipeline applies the minimum requested
	 * frame duration as the sensor VBLANK, which is what lets the IMX362
	 * run high-resolution modes at 60 fps instead of its power-on default.
	 */
	if (settings.getEntry(ANDROID_CONTROL_AE_TARGET_FPS_RANGE, &entry) &&
	    entry.count >= 2) {
		const int32_t minFps = entry.data.i32[0];
		const int32_t maxFps = entry.data.i32[1];
		if (minFps > 0 && maxFps >= minFps) {
			const int64_t minDuration = 1000000LL / maxFps;
			const int64_t maxDuration = 1000000LL / minFps;
			controls.set(controls::FrameDurationLimits,
				     std::array<int64_t, 2>{ minDuration, maxDuration });
		}
	}

	if (settings.getEntry(ANDROID_STATISTICS_FACE_DETECT_MODE, &entry)) {
		const uint8_t *data = entry.data.u8;
		controls.set(controls::draft::FaceDetectMode, data[0]);
	}

	if (settings.getEntry(ANDROID_SENSOR_TEST_PATTERN_MODE, &entry)) {
		const int32_t data = *entry.data.i32;
		int32_t testPatternMode = controls::draft::TestPatternModeOff;
		switch (data) {
		case ANDROID_SENSOR_TEST_PATTERN_MODE_OFF:
			testPatternMode = controls::draft::TestPatternModeOff;
			break;

		case ANDROID_SENSOR_TEST_PATTERN_MODE_SOLID_COLOR:
			testPatternMode = controls::draft::TestPatternModeSolidColor;
			break;

		case ANDROID_SENSOR_TEST_PATTERN_MODE_COLOR_BARS:
			testPatternMode = controls::draft::TestPatternModeColorBars;
			break;

		case ANDROID_SENSOR_TEST_PATTERN_MODE_COLOR_BARS_FADE_TO_GRAY:
			testPatternMode = controls::draft::TestPatternModeColorBarsFadeToGray;
			break;

		case ANDROID_SENSOR_TEST_PATTERN_MODE_PN9:
			testPatternMode = controls::draft::TestPatternModePn9;
			break;

		case ANDROID_SENSOR_TEST_PATTERN_MODE_CUSTOM1:
			testPatternMode = controls::draft::TestPatternModeCustom1;
			break;

		default:
			LOG(HAL, Error)
				<< "Unknown test pattern mode: " << data;

			return -EINVAL;
		}

		controls.set(controls::draft::TestPatternMode, testPatternMode);
	}

	{
		std::lock_guard<std::mutex> lock(afMutex_);
		lensControlAvailable_ =
			camera_->controls().count(controls::LensPosition.id()) > 0;

		if (settings.getEntry(ANDROID_CONTROL_AF_MODE, &entry)) {
			uint8_t newMode = *entry.data.u8;
			if (newMode != afMode_ &&
			    newMode != ANDROID_CONTROL_AF_MODE_OFF) {
				if (lensControlAvailable_) {
					afScanPending_ = true;
					afScanActive_ = false;
					afState_ = ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
				} else {
					afState_ = ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED;
				}
			}
			if (newMode == ANDROID_CONTROL_AF_MODE_OFF) {
				afScanPending_ = false;
				afScanActive_ = false;
				afState_ = ANDROID_CONTROL_AF_STATE_INACTIVE;
			}
			afMode_ = newMode;
		}

		if (settings.getEntry(ANDROID_CONTROL_AF_TRIGGER, &entry)) {
			uint8_t trigger = *entry.data.u8;
			if (trigger == ANDROID_CONTROL_AF_TRIGGER_START) {
				if (lensControlAvailable_) {
					afScanPending_ = true;
					afScanActive_ = false;
					afState_ = ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
				} else {
					afState_ = ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED;
				}
			} else if (trigger == ANDROID_CONTROL_AF_TRIGGER_CANCEL) {
				afScanPending_ = false;
				afScanActive_ = false;
			}
		}

		if (settings.getEntry(ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION,
				      &entry))
			aeCompensationIndex_ = *entry.data.i32;

		auto updateRegion = [&](uint32_t tag, std::array<int32_t, 5> &region,
					bool &valid) {
			if (!settings.getEntry(tag, &entry) || entry.count < 5)
				return;
			std::copy(entry.data.i32, entry.data.i32 + 5,
				  region.begin());
			valid = region[2] > region[0] && region[3] > region[1] &&
				region[4] > 0;
		};
		updateRegion(ANDROID_CONTROL_AE_REGIONS, aeRegion_, aeRegionValid_);
		updateRegion(ANDROID_CONTROL_AWB_REGIONS, awbRegion_, awbRegionValid_);
		updateRegion(ANDROID_CONTROL_AF_REGIONS, afRegion_, afRegionValid_);

		if (afMode_ == ANDROID_CONTROL_AF_MODE_OFF &&
		    settings.getEntry(ANDROID_LENS_FOCUS_DISTANCE, &entry)) {
			lensPosition_ =
				std::clamp(*entry.data.f, 0.0f, 10.0f);
			lensPositionToSend_ = lensPosition_;
		}

		if (camera_->controls().count(controls::ExposureValue.id())) {
			float ev = static_cast<float>(aeCompensationIndex_) / 3.0f
				   + aeMeteringEv_;
			controls.set(controls::ExposureValue,
				     std::clamp(ev, -6.0f, 6.0f));
		}

		if (lensControlAvailable_ &&
		    lensPositionToSend_ != lastSentLensPosition_) {
			controls.set(controls::LensPosition, lensPositionToSend_);
			lastSentLensPosition_ = lensPositionToSend_;
		}
	}

	return 0;
}

void CameraDevice::abortRequest(Camera3RequestDescriptor *descriptor) const
{
	notifyError(descriptor->frameNumber_, nullptr, CAMERA3_MSG_ERROR_REQUEST);

	for (auto &buffer : descriptor->buffers_)
		buffer.status = Camera3RequestDescriptor::Status::Error;

	descriptor->status_ = Camera3RequestDescriptor::Status::Error;
}

bool CameraDevice::isValidRequest(camera3_capture_request_t *camera3Request) const
{
	if (!camera3Request) {
		LOG(HAL, Error) << "No capture request provided";
		return false;
	}

	if (!camera3Request->num_output_buffers ||
	    !camera3Request->output_buffers) {
		LOG(HAL, Error) << "No output buffers provided";
		return false;
	}

	/* configureStreams() has not been called or has failed. */
	if (streams_.empty() || !config_) {
		LOG(HAL, Error) << "No stream is configured";
		return false;
	}

	for (uint32_t i = 0; i < camera3Request->num_output_buffers; i++) {
		const camera3_stream_buffer_t &outputBuffer =
			camera3Request->output_buffers[i];
		if (!outputBuffer.buffer || !(*outputBuffer.buffer)) {
			LOG(HAL, Error) << "Invalid native handle";
			return false;
		}

		const native_handle_t *handle = *outputBuffer.buffer;
		constexpr int kNativeHandleMaxFds = 1024;
		if (handle->numFds < 0 || handle->numFds > kNativeHandleMaxFds) {
			LOG(HAL, Error)
				<< "Invalid number of fds (" << handle->numFds
				<< ") in buffer " << i;
			return false;
		}

		constexpr int kNativeHandleMaxInts = 1024;
		if (handle->numInts < 0 || handle->numInts > kNativeHandleMaxInts) {
			LOG(HAL, Error)
				<< "Invalid number of ints (" << handle->numInts
				<< ") in buffer " << i;
			return false;
		}

		const camera3_stream *camera3Stream = outputBuffer.stream;
		if (!camera3Stream)
			return false;

		const CameraStream *cameraStream =
			static_cast<CameraStream *>(camera3Stream->priv);

		auto found = std::find_if(streams_.begin(), streams_.end(),
					  [cameraStream](const CameraStream &stream) {
						  return &stream == cameraStream;
					  });
		if (found == streams_.end()) {
			LOG(HAL, Error)
				<< "No corresponding configured stream found";
			return false;
		}
	}

	return true;
}

static void logBufferHandleDiag(const char *where, uint32_t frameNumber,
				int index, buffer_handle_t handle)
{
	struct stat st = {};
	int fd = handle && handle->numFds > 0 ? handle->data[0] : -1;
	int ret = fd >= 0 ? fstat(fd, &st) : -1;
	int err = errno;

	LOG(HAL, Debug) << where << ": frame=" << frameNumber
			<< " idx=" << index
			<< " handle=" << static_cast<const void *>(handle)
			<< " version=" << (handle ? handle->version : -1)
			<< " numFds=" << (handle ? handle->numFds : -1)
			<< " numInts=" << (handle ? handle->numInts : -1)
			<< " fd0=" << fd
			<< " fstat=" << ret
			<< " errno=" << (ret < 0 ? err : 0);

	if (!handle)
		return;

	for (int i = 0; i < handle->numFds; ++i) {
		char path[64];
		char target[192] = {};
		struct stat stat = {};

		snprintf(path, sizeof(path), "/proc/self/fd/%d", handle->data[i]);
		ssize_t len = readlink(path, target, sizeof(target) - 1);
		if (len < 0)
			target[0] = '\0';
		if (fstat(handle->data[i], &stat) < 0)
			stat.st_dev = stat.st_ino = 0;

		LOG(HAL, Debug) << "fd[" << i << "]=" << handle->data[i]
				<< " -> " << target
				<< " dev=" << stat.st_dev
				<< " ino=" << stat.st_ino;
	}
}

bool CameraDevice::captureFullResJpeg(Camera3RequestDescriptor *descriptor,
				      camera3_capture_request_t *camera3Request)
{
	FRC_LOGI("Start full-res capture %ux%u (frame=%u)", fullResJpegSize_.width, fullResJpegSize_.height, descriptor->frameNumber_);

	/* Acquire owned handles for all output buffers in this request */
	for (auto &buf : descriptor->buffers_) {
		buf.ownedBuffer = acquireBufferHandle(*buf.camera3Buffer);
		if (!buf.ownedBuffer) {
			LOG(HAL, Error) << "full-res: failed to acquire buffer handle";
			return false;
		}
	}

	/* Preserve focus lens position across temporary reconfigure */
	float savedLens = 0.0f;
	bool sendLens = false;
	{
		std::lock_guard<std::mutex> lock(afMutex_);
		savedLens = lensPosition_;
		sendLens = lensControlAvailable_;
	}

	/* Stop active preview session (keeps streams_ and config_ intact) */
	{
		MutexLocker stateLock(stateMutex_);
		if (state_ == State::Running)
			state_ = State::Flushing;
	}
	camera_->stop();

	auto restorePreview = [&]() {
		{
			std::lock_guard<std::mutex> lock(fullResMutex_);
			fullResActive_ = false;
		}
		if (config_) {
			int r = camera_->configure(config_.get());
			if (r) {
				LOG(HAL, Error) << "full-res: preview reconfigure failed: " << r;
				MutexLocker stateLock(stateMutex_);
				state_ = State::Stopped;
				return;
			}
			r = camera_->start();
			if (r) {
				LOG(HAL, Error) << "full-res: preview restart failed: " << r;
				MutexLocker stateLock(stateMutex_);
				state_ = State::Stopped;
				return;
			}
			MutexLocker stateLock(stateMutex_);
			state_ = State::Running;
		}
	};

	std::unique_ptr<CameraConfiguration> stillCfg =
		camera_->generateConfiguration({ StreamRole::StillCapture });
	if (!stillCfg || stillCfg->empty()) {
		LOG(HAL, Error) << "full-res: generateConfiguration failed";
		restorePreview();
		return false;
	}
	StreamConfiguration &sc = stillCfg->at(0);
	sc.size = fullResJpegSize_;
	sc.pixelFormat = formats::NV12;
	if (stillCfg->validate() == CameraConfiguration::Invalid) {
		LOG(HAL, Error) << "full-res: validate failed for " << fullResJpegSize_;
		restorePreview();
		return false;
	}
	sc.stride = utils::alignUp(sc.size.width, 128);

	FRC_LOGI("Validated stillCfg: %ux%u stride=%u fmt=%s", sc.size.width, sc.size.height, sc.stride, sc.pixelFormat.toString().c_str());
	if (camera_->configure(stillCfg.get()) != 0) {
		FRC_LOGE("configure failed for %ux%u", sc.size.width, sc.size.height);
		restorePreview();
		return false;
	}

	Stream *stillStream = sc.stream();
	auto allocator = std::make_unique<FrameBufferAllocator>(camera_);
	if (allocator->allocate(stillStream) < 0) {
		LOG(HAL, Error) << "full-res: buffer allocation failed";
		restorePreview();
		return false;
	}
	const auto &bufs = allocator->buffers(stillStream);
	if (bufs.empty()) {
		LOG(HAL, Error) << "full-res: no buffers allocated";
		restorePreview();
		return false;
	}

	{
		std::lock_guard<std::mutex> lock(fullResMutex_);
		fullResActive_ = true;
		fullResGotFrame_ = false;
		fullResFrameOk_ = false;
		fullResCapturedBuf_ = nullptr;
	}

	if (camera_->start() != 0) {
		LOG(HAL, Error) << "full-res: camera start failed";
		allocator.reset();
		restorePreview();
		return false;
	}

	/* Capture frames for AE/AWB settle, firing flash strobe on the final frames if requested */
	std::unique_ptr<Request> shotReq;
	FrameBuffer *capturedBuf = nullptr;
	uint64_t sensorTs = 0;
	const int totalShots = bufs.size() >= 2 ? 16 : 1;
	const bool wantFlash = shouldFireFlash(descriptor->settings_, true);
	const int strobeStartShot = totalShots >= 4 ? (totalShots - 4) : 0;
	bool flashStrobeFired = false;
	for (int shot = 0; shot < totalShots; ++shot) {
		if (wantFlash && !flashStrobeFired && shot == strobeStartShot) {
			int fret = FlashLed(flashLedPath_).setFlashStrobe(true);
			if (fret == 0) {
				flashStrobeFired = true;
				FRC_LOGI("full-res flash strobe ON at shot %d/%d", shot, totalShots);
			} else {
				FRC_LOGE("full-res flash strobe failed: %s", strerror(-fret));
			}
		}
		shotReq = camera_->createRequest(0);
		if (!shotReq)
			break;
		shotReq->controls().set(controls::ScalerCrop,
				       getScalerCrop(descriptor->settings_));
		if (sendLens)
			shotReq->controls().set(controls::LensPosition, savedLens);
		FrameBuffer *fb = bufs[shot % bufs.size()].get();
		if (shotReq->addBuffer(stillStream, fb) != 0)
			break;
		{
			std::lock_guard<std::mutex> lock(fullResMutex_);
			fullResGotFrame_ = false;
			fullResFrameOk_ = false;
			fullResCapturedBuf_ = nullptr;
		}
		if (camera_->queueRequest(shotReq.get()) != 0)
			break;
		std::unique_lock<std::mutex> lock(fullResMutex_);
		bool ok = fullResCv_.wait_for(lock, std::chrono::milliseconds(6000),
					      [&]() { return fullResGotFrame_; });
		if (!ok || !fullResFrameOk_ || !fullResCapturedBuf_) {
			FRC_LOGE("shot %d failed (timeout=%d ok=%d buf=%p)", shot, !ok, fullResFrameOk_, fullResCapturedBuf_);
			break;
		}
		capturedBuf = fullResCapturedBuf_;
		FRC_LOGI("shot %d captured OK (planes=%zu)", shot, capturedBuf->planes().size());
		sensorTs = static_cast<uint64_t>(
			shotReq->metadata().get(controls::SensorTimestamp).value_or(0));
	}

	if (flashStrobeFired) {
		FlashLed(flashLedPath_).setFlashStrobe(false);
		if (cameraTorchOn_)
			FlashLed(flashLedPath_).setTorch(true);
		FRC_LOGI("full-res flash strobe OFF");
	}
	descriptor->flashFired_ = flashStrobeFired || cameraTorchOn_;

	bool encodedOk = false;
	if (capturedBuf) {
		/* The full-res frame is written by the ISP and read by the CPU/JPEG
		 * encoder; invalidate before reading and flush after. */
		DmaBufAccessGuard capturedReadGuard(capturedBuf, DMA_BUF_SYNC_READ);
		/* Ensure valid non-zero monotonic boottime shutter timestamp */
		if (sensorTs == 0) {
			struct timespec ts = {};
			clock_gettime(CLOCK_BOOTTIME, &ts);
			sensorTs = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
				   static_cast<uint64_t>(ts.tv_nsec);
		}

		/* Prepare result metadata from shotReq->metadata() BEFORE shotReq.reset() */
		const ControlList &shotMeta = shotReq->metadata();
		descriptor->resultMetadata_ = getResultMetadata(*descriptor, &shotMeta);
		if (!descriptor->resultMetadata_)
			descriptor->resultMetadata_ = std::make_unique<CameraMetadata>(0, 0);
		if (shotMeta.get(controls::SensorTimestamp).value_or(0) !=
		    static_cast<int64_t>(sensorTs)) {
			descriptor->resultMetadata_->updateEntry(
				ANDROID_SENSOR_TIMESTAMP, static_cast<int64_t>(sensorTs));
		}

		notifyShutter(descriptor->frameNumber_, sensorTs);

		MappedFrameBuffer srcMapped(capturedBuf, MappedFrameBuffer::MapFlag::Read);
		const unsigned int srcStride = sc.stride ? sc.stride : sc.size.width;

		for (auto &buf : descriptor->buffers_) {
			/* Wait on any valid acquire fence before CPU/encoder writes */
			if (buf.fence.isValid()) {
				struct pollfd pfd = { buf.fence.get(), POLLIN, 0 };
				poll(&pfd, 1, 3000);
				buf.fence.reset();
			}
			CameraStream *cs = buf.stream;
			camera3_stream_t *c3s = cs->camera3Stream();
			if (c3s == fullResJpegStream_) {
				StreamConfiguration outCfg;
				outCfg.size = sc.size;
				outCfg.pixelFormat = formats::MJPEG;
				PostProcessorJpeg pp(this);
				if (pp.configure(sc, outCfg) != 0) {
					buf.status = Camera3RequestDescriptor::Status::Error;
					continue;
				}
				buf.dstBuffer = std::make_unique<CameraBuffer>(
					buf.ownedBuffer.get(), formats::MJPEG,
					Size(c3s->width, c3s->height),
					PROT_READ | PROT_WRITE);
				if (!buf.dstBuffer || !buf.dstBuffer->isValid()) {
					buf.status = Camera3RequestDescriptor::Status::Error;
					continue;
				}
				buf.srcBuffer = capturedBuf;
				PostProcessor::Status ppStatus = PostProcessor::Status::Error;
				pp.processComplete.connect(
					this, [&](Camera3RequestDescriptor::StreamBuffer *,
						  PostProcessor::Status st) {
						ppStatus = st;
					});
				pp.process(&buf);
				buf.srcBuffer = nullptr;
				buf.dstBuffer.reset();
				if (ppStatus == PostProcessor::Status::Success) {
					buf.status = Camera3RequestDescriptor::Status::Success;
					encodedOk = true;
					FRC_LOGI("JPEG encoded OK: %ux%u", sc.size.width, sc.size.height);
				} else {
					buf.status = Camera3RequestDescriptor::Status::Error;
				}
			} else if (srcMapped.isValid() && !srcMapped.planes().empty() &&
				   cs->configuration().pixelFormat == formats::NV12) {
				const uint8_t *srcY = srcMapped.planes()[0].data();
				const uint8_t *srcUV = srcMapped.planes().size() >= 2
					? srcMapped.planes()[1].data()
					: (srcY + static_cast<size_t>(srcStride) * sc.size.height);
				auto dst = std::make_unique<CameraBuffer>(
					buf.ownedBuffer.get(), formats::NV12,
					cs->configuration().size,
					PROT_READ | PROT_WRITE);
				if (dst && dst->isValid() && dst->numPlanes() >= 2) {
					DmaBufAccessGuard dstWriteGuard(
						buf.ownedBuffer.get(), DMA_BUF_SYNC_WRITE);
					const unsigned int dstStride = cs->configuration().stride
						? cs->configuration().stride
						: cs->configuration().size.width;
					int sr = libyuv::NV12Scale(
						srcY, srcStride,
						srcUV, srcStride,
						sc.size.width, sc.size.height,
						dst->plane(0).data(), dstStride,
						dst->plane(1).data(), dstStride,
						cs->configuration().size.width,
						cs->configuration().size.height,
						libyuv::kFilterBilinear);
					buf.status = (sr == 0)
						? Camera3RequestDescriptor::Status::Success
						: Camera3RequestDescriptor::Status::Error;
				} else {
					buf.status = Camera3RequestDescriptor::Status::Error;
				}
			} else {
				buf.status = Camera3RequestDescriptor::Status::Error;
			}
		}
	}

	/* Tear down full-res session cleanly and resume preview */
	camera_->stop();
	shotReq.reset();
	allocator.reset();
	restorePreview();

	if (!encodedOk) {
		for (auto &buf : descriptor->buffers_) {
			if (buf.status != Camera3RequestDescriptor::Status::Success)
				setBufferStatus(buf, Camera3RequestDescriptor::Status::Error);
		}
	}
	descriptor->status_ = encodedOk
		? Camera3RequestDescriptor::Status::Success
		: Camera3RequestDescriptor::Status::Error;
	return encodedOk;
}

int CameraDevice::processCaptureRequest(camera3_capture_request_t *camera3Request)
{
	if (!isValidRequest(camera3Request))
		return -EINVAL;

	/*
	 * Save the request descriptors for use at completion time.
	 * The descriptor and the associated memory reserved here are freed
	 * at request complete time.
	 */
	auto descriptor = std::make_unique<Camera3RequestDescriptor>(camera_.get(),
								     camera3Request);

	for (uint32_t i = 0; i < camera3Request->num_output_buffers; i++) {
		const camera3_stream_buffer_t &buf = camera3Request->output_buffers[i];
		buffer_handle_t h = buf.buffer ? *buf.buffer : nullptr;
		logBufferHandleDiag("req-in", camera3Request->frame_number, i, h);

		const camera3_stream_t *s = buf.stream;
		LOG(HAL, Debug) << "req-in stream: idx=" << i
				<< " stream=" << static_cast<const void *>(s)
				<< " type=" << (s ? s->stream_type : -1)
				<< " format=" << (s ? static_cast<int>(s->format) : -1)
				<< " size=" << (s ? s->width : 0) << "x"
				<< (s ? s->height : 0)
				<< " slot=" << static_cast<const void *>(buf.buffer)
				<< " acqFence=" << buf.acquire_fence;

		if (h) {
			std::stringstream data;
			for (int j = 0; j < h->numFds + h->numInts; ++j)
				data << h->data[j] << " ";
			LOG(HAL, Debug) << "req-in data: [" << data.str() << "]";
		}
	}

	/*
	 * \todo The Android request model is incremental, settings passed in
	 * previous requests are to be effective until overridden explicitly in
	 * a new request. Do we need to cache settings incrementally here, or is
	 * it handled by the Android camera service ?
	 */
	if (camera3Request->settings)
		lastSettings_ = camera3Request->settings;

	descriptor->settings_ = lastSettings_;

	if (fullResJpegStream_) {
		bool hasFullRes = false;
		for (uint32_t i = 0; i < camera3Request->num_output_buffers; i++) {
			if (camera3Request->output_buffers[i].stream == fullResJpegStream_) {
				hasFullRes = true;
				break;
			}
		}
		if (hasFullRes && captureFullResJpeg(descriptor.get(), camera3Request)) {
			MutexLocker descriptorsLock(descriptorsMutex_);
			descriptors_.push(std::move(descriptor));
			descriptors_.back()->complete_ = true;
			sendCaptureResults();
			return 0;
		}
	}

	LOG(HAL, Debug) << "Queueing request " << descriptor->request_->cookie()
			<< " with " << descriptor->buffers_.size() << " streams";

	/*
	 * Process all the Direct and Internal streams first, they map directly
	 * to a libcamera stream. Streams of type Mapped will be handled later.
	 *
	 * Collect the CameraStream associated to each requested capture stream.
	 * Since requestedStreams is an std:set<>, no duplications can happen.
	 */
	std::set<CameraStream *> requestedStreams;
	for (const auto &[i, buffer] : utils::enumerate(descriptor->buffers_)) {
		CameraStream *cameraStream = buffer.stream;
		camera3_stream_t *camera3Stream = cameraStream->camera3Stream();

		std::stringstream ss;
		ss << i << " - (" << camera3Stream->width << "x"
		   << camera3Stream->height << ")"
		   << "[" << utils::hex(camera3Stream->format) << "] -> "
		   << "(" << cameraStream->configuration().size << ")["
		   << cameraStream->configuration().pixelFormat << "]";

		/*
		 * Inspect the camera stream type, create buffers opportunely
		 * and add them to the Request if required.
		 */
		FrameBuffer *frameBuffer = nullptr;
		UniqueFD acquireFence;

		/*
		 * Take ownership of the handle for the whole request lifetime.
		 * The handle referenced by camera3Buffer is owned by the camera
		 * service and can be released before the request completes.
		 */
		buffer.ownedBuffer = acquireBufferHandle(*buffer.camera3Buffer);
		if (!buffer.ownedBuffer) {
			LOG(HAL, Error) << "Failed to acquire buffer handle";
			return -EINVAL;
		}

		MutexLocker lock(descriptor->streamsProcessMutex_);

		switch (cameraStream->type()) {
		case CameraStream::Type::Mapped:
			/* Mapped streams will be handled in the next loop. */
			continue;

		case CameraStream::Type::Direct:
			/*
			 * Create a libcamera buffer using the dmabuf
			 * descriptors of the camera3Buffer for each stream and
			 * associate it with the Camera3RequestDescriptor for
			 * lifetime management only.
			 */
			buffer.frameBuffer =
				createFrameBuffer(buffer.ownedBuffer.get(),
						  cameraStream->configuration().pixelFormat,
						  cameraStream->configuration().size);
			frameBuffer = buffer.frameBuffer.get();
			acquireFence = std::move(buffer.fence);
			LOG(HAL, Debug) << ss.str() << " (direct)";
			break;

		case CameraStream::Type::Internal:
			/*
			 * Get the frame buffer from the CameraStream internal
			 * buffer pool.
			 *
			 * The buffer has to be returned to the CameraStream
			 * once it has been processed.
			 */
			frameBuffer = cameraStream->getBuffer();
			buffer.internalBuffer = frameBuffer;
			LOG(HAL, Debug) << ss.str() << " (internal)";

			descriptor->pendingStreamsToProcess_.insert(
				{ cameraStream, &buffer });
			break;
		}

		if (!frameBuffer) {
			LOG(HAL, Error) << "Failed to create frame buffer";
			return -ENOMEM;
		}

		auto fence = std::make_unique<Fence>(std::move(acquireFence));
		descriptor->request_->addBuffer(cameraStream->stream(),
						frameBuffer, std::move(fence));

		requestedStreams.insert(cameraStream);
	}

	/*
	 * Now handle the Mapped streams. If no buffer has been added for them
	 * because their corresponding direct source stream is not part of this
	 * particular request, add one here.
	 */
	for (const auto &[i, buffer] : utils::enumerate(descriptor->buffers_)) {
		CameraStream *cameraStream = buffer.stream;
		camera3_stream_t *camera3Stream = cameraStream->camera3Stream();

		if (cameraStream->type() != CameraStream::Type::Mapped)
			continue;

		LOG(HAL, Debug) << i << " - (" << camera3Stream->width << "x"
				<< camera3Stream->height << ")"
				<< "[" << utils::hex(camera3Stream->format) << "] -> "
				<< "(" << cameraStream->configuration().size << ")["
				<< cameraStream->configuration().pixelFormat << "]"
				<< " (mapped)";

		MutexLocker lock(descriptor->streamsProcessMutex_);
		descriptor->pendingStreamsToProcess_.insert({ cameraStream, &buffer });

		/*
		 * Make sure the CameraStream this stream is mapped on has been
		 * added to the request.
		 */
		CameraStream *sourceStream = cameraStream->sourceStream();
		ASSERT(sourceStream);
		if (requestedStreams.find(sourceStream) != requestedStreams.end())
			continue;

		/*
		 * If that's not the case, we need to add a buffer to the request
		 * for this stream.
		 */
		FrameBuffer *frameBuffer = cameraStream->getBuffer();
		buffer.internalBuffer = frameBuffer;

		descriptor->request_->addBuffer(sourceStream->stream(),
						frameBuffer);

		requestedStreams.insert(sourceStream);
	}

	/*
	 * Translate controls from Android to libcamera and queue the request
	 * to the camera.
	 */
	int ret = processControls(descriptor.get());
	if (ret)
		return ret;

	/*
	 * If flush is in progress set the request status to error and place it
	 * on the queue to be later completed. If the camera has been stopped we
	 * have to re-start it to be able to process the request.
	 */
	MutexLocker stateLock(stateMutex_);

	if (state_ == State::Flushing) {
		Camera3RequestDescriptor *rawDescriptor = descriptor.get();
		{
			MutexLocker descriptorsLock(descriptorsMutex_);
			descriptors_.push(std::move(descriptor));
		}
		abortRequest(rawDescriptor);
		completeDescriptor(rawDescriptor);

		return 0;
	}

	if (state_ == State::Stopped) {
		lastSettings_ = {};

		ret = camera_->start();
		if (ret) {
			LOG(HAL, Error) << "Failed to start camera";
			return ret;
		}

		state_ = State::Running;
	}

	if (flashAvailable_) {
		camera_metadata_ro_entry_t fEntry;
		uint8_t reqAeMode = ANDROID_CONTROL_AE_MODE_ON;
		if (descriptor->settings_.getEntry(ANDROID_CONTROL_AE_MODE, &fEntry))
			reqAeMode = *fEntry.data.u8;

		uint8_t reqFlashMode = ANDROID_FLASH_MODE_OFF;
		if (descriptor->settings_.getEntry(ANDROID_FLASH_MODE, &fEntry))
			reqFlashMode = *fEntry.data.u8;

		bool wantCameraTorch =
			(reqAeMode == ANDROID_CONTROL_AE_MODE_ON ||
			 reqAeMode == ANDROID_CONTROL_AE_MODE_OFF) &&
			reqFlashMode == ANDROID_FLASH_MODE_TORCH;

		if (wantCameraTorch != cameraTorchOn_) {
			if (FlashLed(flashLedPath_).setTorch(wantCameraTorch) == 0)
				cameraTorchOn_ = wantCameraTorch;
		}

		if (cameraTorchOn_) {
			descriptor->flashFired_ = true;
		} else {
			uint8_t intent = ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW;
			if (descriptor->settings_.getEntry(ANDROID_CONTROL_CAPTURE_INTENT, &fEntry))
				intent = *fEntry.data.u8;
			bool isStill =
				intent == ANDROID_CONTROL_CAPTURE_INTENT_STILL_CAPTURE ||
				intent == ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_SNAPSHOT;
			if (!isStill) {
				for (const auto &b : descriptor->buffers_) {
					if (b.stream->camera3Stream()->format == HAL_PIXEL_FORMAT_BLOB) {
						isStill = true;
						break;
					}
				}
			}
			if (shouldFireFlash(descriptor->settings_, isStill)) {
				if (FlashLed(flashLedPath_).setFlashStrobe(true) == 0) {
					descriptor->flashStrobeActive_ = true;
					descriptor->flashFired_ = true;
				}
			}
		}
	}

	Request *request = descriptor->request_.get();

	{
		MutexLocker descriptorsLock(descriptorsMutex_);
		descriptors_.push(std::move(descriptor));
	}

	camera_->queueRequest(request);

	return 0;
}

void CameraDevice::processLiveFrame(Request *request)
{
	const FrameBuffer *frame = nullptr;
	const Stream *selected = nullptr;
	uint64_t bestArea = 0;

	for (const auto &[stream, buffer] : request->buffers()) {
		const StreamConfiguration &cfg = stream->configuration();
		if (cfg.pixelFormat != formats::NV12 || cfg.size.width < 320 ||
		    cfg.size.height < 240)
			continue;
		uint64_t area = static_cast<uint64_t>(cfg.size.width) *
				cfg.size.height;
		if (!frame || area > bestArea) {
			frame = buffer;
			selected = stream;
			bestArea = area;
		}
	}
	if (!frame)
		return;

	const int liveSyncFd = (!frame->planes().empty() && frame->planes()[0].fd.get() >= 0)
				       ? frame->planes()[0].fd.get()
				       : -1;
	struct LiveDmaBufSyncGuard {
		int fd;
		explicit LiveDmaBufSyncGuard(int f) : fd(f)
		{
			if (fd >= 0) {
				struct DmaBufSync { uint64_t flags; };
				DmaBufSync sync{ 1ULL /* DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ */ };
				ioctl(fd, 0x40086200UL, &sync);
			}
		}
		~LiveDmaBufSyncGuard()
		{
			if (fd >= 0) {
				struct DmaBufSync { uint64_t flags; };
				DmaBufSync sync{ 5ULL /* DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ */ };
				ioctl(fd, 0x40086200UL, &sync);
			}
		}
	} liveSyncGuard(liveSyncFd);
	MappedFrameBuffer mapped(frame, MappedFrameBuffer::MapFlag::Read);
	if (!mapped.isValid() || mapped.planes().empty())
		return;

	const StreamConfiguration &cfg = selected->configuration();
	const unsigned int width = cfg.size.width;
	const unsigned int height = cfg.size.height;
	const std::span<uint8_t> &yPlane = mapped.planes()[0];
	const uint8_t *yData = yPlane.data();
	unsigned int stride = cfg.stride ? cfg.stride : yPlane.size() / height;
	if (!yData || stride == 0)
		return;

	std::array<int32_t, 5> aeRegion;
	bool aeValid;
	{
		std::lock_guard<std::mutex> lock(afMutex_);
		aeRegion = aeRegion_;
		aeValid = aeRegionValid_;
	}

	/* Sample center 50% mean Y luma for ON_AUTO_FLASH decision. */
	{
		uint64_t lumaSum = 0;
		uint64_t lumaCount = 0;
		const unsigned int lx0 = width / 4;
		const unsigned int lx1 = (width * 3) / 4;
		const unsigned int ly0 = height / 4;
		const unsigned int ly1 = (height * 3) / 4;
		for (unsigned int y = ly0; y < ly1; y += 16) {
			const uint8_t *row = yData + y * stride;
			for (unsigned int x = lx0; x < lx1; x += 16) {
				lumaSum += row[x];
				lumaCount++;
			}
		}
		if (lumaCount > 0) {
			float meanY = static_cast<float>(lumaSum) / static_cast<float>(lumaCount);
			std::lock_guard<std::mutex> lock(afMutex_);
			lastPreviewLuma_ = meanY;
			if (meanY < 55.0f)
				autoFlashRequired_ = true;
			else if (meanY > 75.0f)
				autoFlashRequired_ = false;
		}
	}

	double regionSum = 0.0;
	uint64_t regionSamples = 0;
	if (aeValid) {
		unsigned int x0 = std::min<unsigned int>(aeRegion[0] * width / 4032, width - 1);
		unsigned int x1 = std::min<unsigned int>(aeRegion[2] * width / 4032, width);
		unsigned int y0 = std::min<unsigned int>(aeRegion[1] * height / 3024, height - 1);
		unsigned int y1 = std::min<unsigned int>(aeRegion[3] * height / 3024, height);
		if (x1 <= x0) x1 = std::min<unsigned int>(x0 + 1, width);
		if (y1 <= y0) y1 = std::min<unsigned int>(y0 + 1, height);
		unsigned int step = std::max<unsigned int>(2, std::min(x1 - x0, y1 - y0) / 64);
		for (unsigned int y = y0; y < y1; y += step)
			for (unsigned int x = x0; x < x1; x += step) {
				regionSum += yData[y * stride + x];
				regionSamples++;
			}
	}

	/* Tap-to-focus ROI (or center 50% crop) Laplacian sharpness metric. */
	std::array<int32_t, 5> afRegion;
	bool afValid;
	{
		std::lock_guard<std::mutex> lock(afMutex_);
		afRegion = afRegion_;
		afValid = afRegionValid_;
	}
	unsigned int sx0 = width / 4, sx1 = width * 3 / 4;
	unsigned int sy0 = height / 4, sy1 = height * 3 / 4;
	if (afValid) {
		unsigned int rx0 = std::min<unsigned int>(afRegion[0] * width / 4032, width - 1);
		unsigned int rx1 = std::min<unsigned int>(afRegion[2] * width / 4032, width);
		unsigned int ry0 = std::min<unsigned int>(afRegion[1] * height / 3024, height - 1);
		unsigned int ry1 = std::min<unsigned int>(afRegion[3] * height / 3024, height);
		if (rx1 > rx0 && ry1 > ry0) {
			sx0 = std::clamp<unsigned int>(rx0, width / 8, width * 7 / 8);
			sx1 = std::clamp<unsigned int>(rx1, width / 8, width * 7 / 8);
			sy0 = std::clamp<unsigned int>(ry0, height / 8, height * 7 / 8);
			sy1 = std::clamp<unsigned int>(ry1, height / 8, height * 7 / 8);
			if (sx1 - sx0 < 160 && width >= 200) {
				unsigned int cx = (sx0 + sx1) / 2;
				sx0 = cx > 80 ? cx - 80 : 1;
				sx1 = std::min(width - 1, sx0 + 160);
			}
			if (sy1 - sy0 < 120 && height >= 160) {
				unsigned int cy = (sy0 + sy1) / 2;
				sy0 = cy > 60 ? cy - 60 : 1;
				sy1 = std::min(height - 1, sy0 + 120);
			}
		}
	}
	uint64_t sharpSum = 0;
	uint64_t sharpCount = 0;
	constexpr unsigned int kSharpStep = 6;
	for (unsigned int y = std::max<unsigned int>(sy0, 1);
	     y + 1 < std::min<unsigned int>(sy1, height - 1); y += kSharpStep) {
		const uint8_t *row = yData + y * stride;
		const uint8_t *prev = row - stride;
		const uint8_t *next = row + stride;
		for (unsigned int x = sx0 + 1; x + 1 < sx1; x += kSharpStep) {
			int center = 4 * row[x] - row[x - 1] - row[x + 1] -
				     prev[x] - next[x];
			sharpSum += std::abs(center);
			sharpCount++;
		}
	}
	float sharpness = sharpCount ? static_cast<float>(sharpSum) / sharpCount : 0.0f;
	float frameMean = regionSamples ? static_cast<float>(regionSum / regionSamples) : 0.0f;

	std::lock_guard<std::mutex> lock(afMutex_);
	liveFrameCount_++;

	if (frameMean > 1.0f) {
		float targetEv = std::clamp(std::log2(128.0f / frameMean),
					    -1.5f, 1.5f);
		aeMeteringEv_ = aeMeteringEv_ * 0.85f + targetEv * 0.15f;
		if (liveFrameCount_ % 30 == 0)
			LOG(HAL, Info) << "AE metering mean " << frameMean
				       << " ev " << aeMeteringEv_;
	} else {
		aeMeteringEv_ *= 0.8f;
	}

	static constexpr float kCoarsePositions[] = { 0.0f, 1.8f, 3.6f, 5.4f,
						      7.5f, 10.0f };
	constexpr unsigned int kCoarseCount =
		sizeof(kCoarsePositions) / sizeof(kCoarsePositions[0]);
	constexpr unsigned int kSettleFrames = 5;

	if (afScanPending_) {
		afScanPending_ = false;
		afScanActive_ = true;
		afStage_ = 0;
		afDropCount_ = 0;
		afFineCount_ = 0;
		afScanIndex_ = 0;
		afScanFrames_ = 0;
		afBestSharpness_ = -1.0f;
		afBestPosition_ = kCoarsePositions[0];
		lensPosition_ = kCoarsePositions[0];
		lensPositionToSend_ = lensPosition_;
		afState_ = ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
	}

	if (afScanActive_) {
		if (afScanFrames_ >= kSettleFrames) {
			float curPos = (afStage_ == 0) ? kCoarsePositions[afScanIndex_]
						       : afFinePositions_[afScanIndex_];
			if (sharpness > afBestSharpness_) {
				afBestSharpness_ = sharpness;
				afBestPosition_ = curPos;
				afDropCount_ = 0;
			} else if (afStage_ == 0 && afScanIndex_ >= 2 &&
				   sharpness < afBestSharpness_ * 0.80f) {
				afDropCount_++;
			}
			AF_LOGI("stage=%u idx=%u pos=%.2f sharp=%.2f best=%.2f@%.2f",
				afStage_, afScanIndex_, curPos, sharpness, afBestSharpness_, afBestPosition_);
			afScanIndex_++;
			afScanFrames_ = 0;

			if (afStage_ == 0) {
				if (afScanIndex_ >= kCoarseCount || afDropCount_ >= 2) {
					/* Build deduplicated fine refinement steps around coarse peak */
					static constexpr float kOffsets[] = { -0.9f, -0.45f, 0.45f, 0.9f };
					afFineCount_ = 0;
					for (float off : kOffsets) {
						float p = std::clamp(afBestPosition_ + off, 0.0f, 10.0f);
						if (std::fabs(p - afBestPosition_) < 0.1f)
							continue;
						bool dup = false;
						for (unsigned int k = 0; k < afFineCount_; k++) {
							if (std::fabs(afFinePositions_[k] - p) < 0.1f) {
								dup = true;
								break;
							}
						}
						if (!dup && afFineCount_ < 4)
							afFinePositions_[afFineCount_++] = p;
					}
					if (afFineCount_ > 0) {
						afStage_ = 1;
						afScanIndex_ = 0;
						lensPosition_ = afFinePositions_[0];
						lensPositionToSend_ = lensPosition_;
					} else {
						lensPosition_ = afBestPosition_;
						lensPositionToSend_ = lensPosition_;
						afScanActive_ = false;
						afState_ = ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED;
						AF_LOGI("AF 2-stage locked: pos=%.2f sharp=%.2f",
							afBestPosition_, afBestSharpness_);
					}
				} else {
					lensPosition_ = kCoarsePositions[afScanIndex_];
					lensPositionToSend_ = lensPosition_;
				}
			} else {
				if (afScanIndex_ >= afFineCount_) {
					lensPosition_ = afBestPosition_;
					lensPositionToSend_ = lensPosition_;
					afScanActive_ = false;
					afState_ = ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED;
					AF_LOGI("AF 2-stage locked: pos=%.2f sharp=%.2f",
						afBestPosition_, afBestSharpness_);
				} else {
					lensPosition_ = afFinePositions_[afScanIndex_];
					lensPositionToSend_ = lensPosition_;
				}
			}
		} else {
			afScanFrames_++;
		}
	}
}

void CameraDevice::applyPreviewLetterbox(
	Camera3RequestDescriptor::StreamBuffer &buffer)
{
	if (!previewLetterboxStream_ ||
	    buffer.stream->type() != CameraStream::Type::Direct ||
	    buffer.stream->camera3Stream() != previewLetterboxStream_)
		return;

	camera3_stream_t *stream = previewLetterboxStream_;
	const Size size(stream->width, stream->height);
	CameraBuffer image(buffer.ownedBuffer.get(), formats::NV12, size,
			   PROT_READ | PROT_WRITE);
	if (!image.isValid() || image.numPlanes() < 2)
		return;

	DmaBufAccessGuard guard(buffer.ownedBuffer.get(), DMA_BUF_SYNC_WRITE);

	const uint32_t w = stream->width;
	const uint32_t h = stream->height;
	const Rectangle &c = previewLetterboxContent_;
	uint8_t *yPlane = image.plane(0).data();
	uint8_t *uvPlane = image.plane(1).data();
	if (!yPlane || !uvPlane)
		return;

	const uint32_t yStride = image.stride(0);
	const uint32_t uvStride = image.stride(1);

	/* Fill the top and bottom bars (Y=16, UV=128 limited-range black). */
	for (uint32_t y = 0; y < c.y; ++y)
		memset(yPlane + static_cast<size_t>(y) * yStride, 16, yStride);
	for (uint32_t y = c.y + c.height; y < h; ++y)
		memset(yPlane + static_cast<size_t>(y) * yStride, 16, yStride);
	for (uint32_t y = c.y; y < c.y + c.height; ++y) {
		uint8_t *row = yPlane + static_cast<size_t>(y) * yStride;
		if (c.x)
			memset(row, 16, c.x);
		if (c.x + c.width < w)
			memset(row + c.x + c.width, 16, w - c.x - c.width);
	}

	const uint32_t uvH = h / 2;
	for (uint32_t y = 0; y < c.y / 2; ++y)
		memset(uvPlane + static_cast<size_t>(y) * uvStride, 128, uvStride);
	for (uint32_t y = (c.y + c.height) / 2; y < uvH; ++y)
		memset(uvPlane + static_cast<size_t>(y) * uvStride, 128, uvStride);
	for (uint32_t y = c.y / 2; y < (c.y + c.height) / 2; ++y) {
		uint8_t *row = uvPlane + static_cast<size_t>(y) * uvStride;
		if (c.x)
			memset(row, 128, c.x);
		if (c.x + c.width < w)
			memset(row + c.x + c.width, 128, w - c.x - c.width);
	}
}

void CameraDevice::requestComplete(Request *request)
{
	{
		std::lock_guard<std::mutex> lock(fullResMutex_);
		if (fullResActive_) {
			fullResFrameOk_ = (request->status() == Request::RequestComplete);
			if (fullResFrameOk_ && !request->buffers().empty())
				fullResCapturedBuf_ = request->buffers().begin()->second;
			else
				fullResCapturedBuf_ = nullptr;
			fullResGotFrame_ = true;
			fullResCv_.notify_all();
			return;
		}
	}

	Camera3RequestDescriptor *descriptor =
		reinterpret_cast<Camera3RequestDescriptor *>(request->cookie());

	if (descriptor->flashStrobeActive_) {
		FlashLed(flashLedPath_).setFlashStrobe(false);
		descriptor->flashStrobeActive_ = false;
	}

	/*
	 * Prepare the capture result for the Android camera stack.
	 *
	 * The buffer status is set to Success and later changed to Error if
	 * post-processing/compression fails.
	 */
	for (auto &buffer : descriptor->buffers_) {
		CameraStream *stream = buffer.stream;

		/*
		 * Streams of type Direct have been queued to the
		 * libcamera::Camera and their acquire fences have
		 * already been waited on by the library.
		 *
		 * Acquire fences of streams of type Internal and Mapped
		 * will be handled during post-processing.
		 */
		if (stream->type() == CameraStream::Type::Direct) {
			/* If handling of the fence has failed restore buffer.fence. */
			std::unique_ptr<Fence> fence = buffer.frameBuffer->releaseFence();
			if (fence)
				buffer.fence = fence->release();
		}
		buffer.status = Camera3RequestDescriptor::Status::Success;
	}

	/*
	 * If the Request has failed, abort the request by notifying the error
	 * and complete the request with all buffers in error state.
	 */
	if (request->status() != Request::RequestComplete) {
		LOG(HAL, Error) << "Request " << request->cookie()
				<< " not successfully completed: "
				<< request->status();

		abortRequest(descriptor);
		completeDescriptor(descriptor);

		return;
	}

	/*
	 * Notify shutter as soon as we have verified we have a valid request.
	 *
	 * \todo The shutter event notification should be sent to the framework
	 * as soon as possible, earlier than request completion time.
	 */
	/* Mask photo-mode preview to the still JPEG aspect ratio (16:9 bars). */
	for (auto &buffer : descriptor->buffers_)
		applyPreviewLetterbox(buffer);

	uint64_t sensorTimestamp = static_cast<uint64_t>(request->metadata()
								 .get(controls::SensorTimestamp)
								 .value_or(0));
	notifyShutter(descriptor->frameNumber_, sensorTimestamp);

		processLiveFrame(request);

	LOG(HAL, Debug) << "Request " << request->cookie() << " completed with "
			<< descriptor->request_->buffers().size() << " streams";

	/*
	 * Generate the metadata associated with the captured buffers.
	 *
	 * Notify if the metadata generation has failed, but continue processing
	 * buffers and return an empty metadata pack.
	 */
	descriptor->resultMetadata_ = getResultMetadata(*descriptor);
	if (!descriptor->resultMetadata_) {
		notifyError(descriptor->frameNumber_, nullptr, CAMERA3_MSG_ERROR_RESULT);

		/*
		 * The camera framework expects an empty metadata pack on error.
		 *
		 * \todo Check that the post-processor code handles this situation
		 * correctly.
		 */
		descriptor->resultMetadata_ = std::make_unique<CameraMetadata>(0, 0);
	}

	/* Handle post-processing. */
	MutexLocker locker(descriptor->streamsProcessMutex_);

	/*
	 * Queue all the post-processing streams request at once. The completion
	 * slot streamProcessingComplete() can only execute when we are out
	 * this critical section. This helps to handle synchronous errors here
	 * itself.
	 */
	auto iter = descriptor->pendingStreamsToProcess_.begin();
	while (iter != descriptor->pendingStreamsToProcess_.end()) {
		CameraStream *stream = iter->first;
		Camera3RequestDescriptor::StreamBuffer *buffer = iter->second;

		FrameBuffer *src = request->findBuffer(stream->stream());
		if (!src) {
			LOG(HAL, Error) << "Failed to find a source stream buffer";
			setBufferStatus(*buffer, Camera3RequestDescriptor::Status::Error);
			iter = descriptor->pendingStreamsToProcess_.erase(iter);
			continue;
		}

		buffer->srcBuffer = src;

		++iter;
		int ret = stream->process(buffer);
		if (ret) {
			setBufferStatus(*buffer, Camera3RequestDescriptor::Status::Error);
			descriptor->pendingStreamsToProcess_.erase(stream);

			/*
			 * If the framebuffer is internal to CameraStream return
			 * it back now that we're done processing it.
			 */
			if (buffer->internalBuffer)
				stream->putBuffer(buffer->internalBuffer);
		}
	}

	if (descriptor->pendingStreamsToProcess_.empty()) {
		locker.unlock();
		completeDescriptor(descriptor);
	}
}

/**
 * \brief Complete the Camera3RequestDescriptor
 * \param[in] descriptor The Camera3RequestDescriptor that has completed
 *
 * The function marks the Camera3RequestDescriptor as 'complete'. It shall be
 * called when all the streams in the Camera3RequestDescriptor have completed
 * capture (or have been generated via post-processing) and the request is ready
 * to be sent back to the framework.
 *
 * \context This function is \threadsafe.
 */
void CameraDevice::completeDescriptor(Camera3RequestDescriptor *descriptor)
{
	MutexLocker lock(descriptorsMutex_);
	descriptor->complete_ = true;

	sendCaptureResults();
}

/**
 * \brief Sequentially send capture results to the framework
 *
 * Iterate over the descriptors queue to send completed descriptors back to the
 * framework, in the same order as they have been queued. For each complete
 * descriptor, populate a locally-scoped camera3_capture_result_t from the
 * descriptor, send the capture result back by calling the
 * process_capture_result() callback, and remove the descriptor from the queue.
 * Stop iterating if the descriptor at the front of the queue is not complete.
 *
 * This function should never be called directly in the codebase. Use
 * completeDescriptor() instead.
 */
void CameraDevice::sendCaptureResults()
{
	while (!descriptors_.empty() && !descriptors_.front()->isPending()) {
		auto descriptor = std::move(descriptors_.front());
		descriptors_.pop();

		camera3_capture_result_t captureResult = {};

		captureResult.frame_number = descriptor->frameNumber_;

		if (descriptor->resultMetadata_)
			captureResult.result =
				descriptor->resultMetadata_->getMetadata();

		std::vector<camera3_stream_buffer_t> resultBuffers;
		resultBuffers.reserve(descriptor->buffers_.size());

		for (auto &buffer : descriptor->buffers_) {
			camera3_buffer_status status = CAMERA3_BUFFER_STATUS_ERROR;

			if (buffer.status == Camera3RequestDescriptor::Status::Success)
				status = CAMERA3_BUFFER_STATUS_OK;

			logBufferHandleDiag("res-out", descriptor->frameNumber_,
					    resultBuffers.size(),
					    buffer.ownedBuffer.get());

			/*
			 * Pass the buffer fence back to the camera framework as
			 * a release fence. This instructs the framework to wait
			 * on the acquire fence in case we haven't done so
			 * ourselves for any reason.
			 */
			resultBuffers.push_back({ buffer.stream->camera3Stream(),
						  buffer.camera3Buffer, status,
						  -1, buffer.fence.release() });
		}

		captureResult.num_output_buffers = resultBuffers.size();
		captureResult.output_buffers = resultBuffers.data();

		if (descriptor->status_ == Camera3RequestDescriptor::Status::Success)
			captureResult.partial_result = 1;

		callbacks_->process_capture_result(callbacks_, &captureResult);
	}
}

void CameraDevice::setBufferStatus(Camera3RequestDescriptor::StreamBuffer &streamBuffer,
				   Camera3RequestDescriptor::Status status)
{
	streamBuffer.status = status;
	if (status != Camera3RequestDescriptor::Status::Success) {
		notifyError(streamBuffer.request->frameNumber_,
			    streamBuffer.stream->camera3Stream(),
			    CAMERA3_MSG_ERROR_BUFFER);

		/* Also set error status on entire request descriptor. */
		streamBuffer.request->status_ =
			Camera3RequestDescriptor::Status::Error;
	}
}

/**
 * \brief Handle post-processing completion of a stream in a capture request
 * \param[in] streamBuffer The StreamBuffer for which processing is complete
 * \param[in] status Stream post-processing status
 *
 * This function is called from the post-processor's thread whenever a camera
 * stream has finished post processing. The corresponding entry is dropped from
 * the descriptor's pendingStreamsToProcess_ map.
 *
 * If the pendingStreamsToProcess_ map is then empty, all streams requiring to
 * be generated from post-processing have been completed. Mark the descriptor as
 * complete using completeDescriptor() in that case.
 */
void CameraDevice::streamProcessingComplete(Camera3RequestDescriptor::StreamBuffer *streamBuffer,
					    Camera3RequestDescriptor::Status status)
{
	setBufferStatus(*streamBuffer, status);

	/*
	 * If the framebuffer is internal to CameraStream return it back now
	 * that we're done processing it.
	 */
	if (streamBuffer->internalBuffer)
		streamBuffer->stream->putBuffer(streamBuffer->internalBuffer);

	Camera3RequestDescriptor *request = streamBuffer->request;

	{
		MutexLocker locker(request->streamsProcessMutex_);

		request->pendingStreamsToProcess_.erase(streamBuffer->stream);
		if (!request->pendingStreamsToProcess_.empty())
			return;
	}

	completeDescriptor(streamBuffer->request);
}

std::string CameraDevice::logPrefix() const
{
	return "'" + camera_->id() + "'";
}

void CameraDevice::notifyShutter(uint32_t frameNumber, uint64_t timestamp)
{
	camera3_notify_msg_t notify = {};

	notify.type = CAMERA3_MSG_SHUTTER;
	notify.message.shutter.frame_number = frameNumber;
	notify.message.shutter.timestamp = timestamp;

	callbacks_->notify(callbacks_, &notify);
}

void CameraDevice::notifyError(uint32_t frameNumber, camera3_stream_t *stream,
			       camera3_error_msg_code code) const
{
	camera3_notify_msg_t notify = {};

	notify.type = CAMERA3_MSG_ERROR;
	notify.message.error.error_stream = stream;
	notify.message.error.frame_number = frameNumber;
	notify.message.error.error_code = code;

	callbacks_->notify(callbacks_, &notify);
}

/*
 * Produce a set of fixed result metadata.
 */
std::unique_ptr<CameraMetadata>
CameraDevice::getResultMetadata(const Camera3RequestDescriptor &descriptor,
				const ControlList *metadataOverride)
{
	std::lock_guard<std::mutex> afLock(afMutex_);
	const ControlList &metadata = metadataOverride ? *metadataOverride : descriptor.request_->metadata();
	const CameraMetadata &settings = descriptor.settings_;
	camera_metadata_ro_entry_t entry;
	bool found;

	/*
	 * \todo Keep this in sync with the actual number of entries.
	 * Currently: 40 entries, 156 bytes
	 *
	 * Reserve more space for the JPEG metadata set by the post-processor.
	 * Currently:
	 * ANDROID_JPEG_GPS_COORDINATES (double x 3) = 24 bytes
	 * ANDROID_JPEG_GPS_PROCESSING_METHOD (byte x 32) = 32 bytes
	 * ANDROID_JPEG_GPS_TIMESTAMP (int64) = 8 bytes
	 * ANDROID_JPEG_SIZE (int32_t) = 4 bytes
	 * ANDROID_JPEG_QUALITY (byte) = 1 byte
	 * ANDROID_JPEG_ORIENTATION (int32_t) = 4 bytes
	 * ANDROID_JPEG_THUMBNAIL_QUALITY (byte) = 1 byte
	 * ANDROID_JPEG_THUMBNAIL_SIZE (int32 x 2) = 8 bytes
	 * Total bytes for JPEG metadata: 82
	 */
	std::unique_ptr<CameraMetadata> resultMetadata =
		std::make_unique<CameraMetadata>(160, 512);
	if (!resultMetadata->isValid()) {
		LOG(HAL, Error) << "Failed to allocate result metadata";
		return nullptr;
	}

	/*
	 * \todo The value of the results metadata copied from the settings
	 * will have to be passed to the libcamera::Camera and extracted
	 * from libcamera::Request::metadata.
	 */

	uint8_t value = ANDROID_COLOR_CORRECTION_ABERRATION_MODE_OFF;
	resultMetadata->addEntry(ANDROID_COLOR_CORRECTION_ABERRATION_MODE,
				 value);

	value = ANDROID_CONTROL_AE_ANTIBANDING_MODE_OFF;
	resultMetadata->addEntry(ANDROID_CONTROL_AE_ANTIBANDING_MODE, value);

	int32_t value32 = 0;
	resultMetadata->addEntry(ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION,
				 static_cast<int32_t>(aeCompensationIndex_));

	value = ANDROID_CONTROL_AE_LOCK_OFF;
	resultMetadata->addEntry(ANDROID_CONTROL_AE_LOCK, value);

	value = ANDROID_CONTROL_AE_MODE_ON;
	if (settings.getEntry(ANDROID_CONTROL_AE_MODE, &entry))
		value = *entry.data.u8;
	resultMetadata->addEntry(ANDROID_CONTROL_AE_MODE, value);

	if (aeRegionValid_)
		resultMetadata->addEntry(ANDROID_CONTROL_AE_REGIONS,
					 aeRegion_.data(), 5);
	if (awbRegionValid_)
		resultMetadata->addEntry(ANDROID_CONTROL_AWB_REGIONS,
					 awbRegion_.data(), 5);
	if (afRegionValid_)
		resultMetadata->addEntry(ANDROID_CONTROL_AF_REGIONS,
					 afRegion_.data(), 5);

	if (settings.getEntry(ANDROID_CONTROL_AE_TARGET_FPS_RANGE, &entry))
		/*
		 * \todo Retrieve the AE FPS range from the libcamera metadata.
		 * As libcamera does not support that control, as a temporary
		 * workaround return what the framework asked.
		 */
		resultMetadata->addEntry(ANDROID_CONTROL_AE_TARGET_FPS_RANGE,
					 entry.data.i32, 2);

	found = settings.getEntry(ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER, &entry);
	value = found ? *entry.data.u8 :
			(uint8_t)ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_IDLE;
	resultMetadata->addEntry(ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER, value);

	{
		uint8_t resAeMode = ANDROID_CONTROL_AE_MODE_ON;
		if (settings.getEntry(ANDROID_CONTROL_AE_MODE, &entry))
			resAeMode = *entry.data.u8;
		bool dark = autoFlashRequired_; /* afMutex_ already held by afLock */
		if (flashAvailable_ &&
		    (resAeMode == ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH ||
		     (resAeMode == ANDROID_CONTROL_AE_MODE_ON_AUTO_FLASH && dark)))
			value = ANDROID_CONTROL_AE_STATE_FLASH_REQUIRED;
		else
			value = ANDROID_CONTROL_AE_STATE_CONVERGED;
	}
	resultMetadata->addEntry(ANDROID_CONTROL_AE_STATE, value);

	value = afMode_;
	resultMetadata->addEntry(ANDROID_CONTROL_AF_MODE, value);

	value = afState_;
	resultMetadata->addEntry(ANDROID_CONTROL_AF_STATE, value);

	value = ANDROID_CONTROL_AF_TRIGGER_IDLE;
	resultMetadata->addEntry(ANDROID_CONTROL_AF_TRIGGER, value);

	value = ANDROID_CONTROL_AWB_MODE_AUTO;
	if (settings.getEntry(ANDROID_CONTROL_AWB_MODE, &entry))
		value = *entry.data.u8;
	resultMetadata->addEntry(ANDROID_CONTROL_AWB_MODE, value);

	value = ANDROID_CONTROL_AWB_LOCK_OFF;
	resultMetadata->addEntry(ANDROID_CONTROL_AWB_LOCK, value);

	value = ANDROID_CONTROL_AWB_STATE_CONVERGED;
	resultMetadata->addEntry(ANDROID_CONTROL_AWB_STATE, value);

	value = ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW;
	if (settings.getEntry(ANDROID_CONTROL_CAPTURE_INTENT, &entry))
		value = *entry.data.u8;
	resultMetadata->addEntry(ANDROID_CONTROL_CAPTURE_INTENT, value);

	value = ANDROID_CONTROL_EFFECT_MODE_OFF;
	resultMetadata->addEntry(ANDROID_CONTROL_EFFECT_MODE, value);

	value = ANDROID_CONTROL_MODE_AUTO;
	resultMetadata->addEntry(ANDROID_CONTROL_MODE, value);

	value = ANDROID_CONTROL_SCENE_MODE_DISABLED;
	resultMetadata->addEntry(ANDROID_CONTROL_SCENE_MODE, value);

	value = ANDROID_CONTROL_VIDEO_STABILIZATION_MODE_OFF;
	resultMetadata->addEntry(ANDROID_CONTROL_VIDEO_STABILIZATION_MODE, value);

	if (!flashAvailable_) {
		value = ANDROID_FLASH_MODE_OFF;
		resultMetadata->addEntry(ANDROID_FLASH_MODE, value);
		value = ANDROID_FLASH_STATE_UNAVAILABLE;
		resultMetadata->addEntry(ANDROID_FLASH_STATE, value);
	} else {
		uint8_t resAeMode = ANDROID_CONTROL_AE_MODE_ON;
		if (settings.getEntry(ANDROID_CONTROL_AE_MODE, &entry))
			resAeMode = *entry.data.u8;
		uint8_t reqFlashMode = ANDROID_FLASH_MODE_OFF;
		if (settings.getEntry(ANDROID_FLASH_MODE, &entry))
			reqFlashMode = *entry.data.u8;

		uint8_t outFlashMode = ANDROID_FLASH_MODE_OFF;
		uint8_t outFlashState = ANDROID_FLASH_STATE_READY;
		if (descriptor.flashFired_) {
			if ((resAeMode == ANDROID_CONTROL_AE_MODE_ON ||
			     resAeMode == ANDROID_CONTROL_AE_MODE_OFF) &&
			    reqFlashMode == ANDROID_FLASH_MODE_TORCH)
				outFlashMode = ANDROID_FLASH_MODE_TORCH;
			else
				outFlashMode = ANDROID_FLASH_MODE_SINGLE;
			outFlashState = ANDROID_FLASH_STATE_FIRED;
		} else if (resAeMode == ANDROID_CONTROL_AE_MODE_ON ||
			   resAeMode == ANDROID_CONTROL_AE_MODE_OFF) {
			outFlashMode = reqFlashMode;
		}
		resultMetadata->addEntry(ANDROID_FLASH_MODE, outFlashMode);
		resultMetadata->addEntry(ANDROID_FLASH_STATE, outFlashState);
	}

	if (settings.getEntry(ANDROID_LENS_APERTURE, &entry))
		resultMetadata->addEntry(ANDROID_LENS_APERTURE, entry.data.f, 1);
	else
		resultMetadata->addEntry(ANDROID_LENS_APERTURE,
					 capabilities_.fNumber() > 0.0f ? capabilities_.fNumber() : 1.0f);

	float focal_length = capabilities_.focalLength() > 0.0f ? capabilities_.focalLength() : 1.0f;
	resultMetadata->addEntry(ANDROID_LENS_FOCAL_LENGTH, focal_length);

	resultMetadata->addEntry(ANDROID_LENS_FOCUS_DISTANCE,
				 static_cast<float>(lensPosition_));
	value = afScanActive_ ? ANDROID_LENS_STATE_MOVING :
				ANDROID_LENS_STATE_STATIONARY;
	resultMetadata->addEntry(ANDROID_LENS_STATE, value);

	value = lensControlAvailable_
			? ANDROID_LENS_OPTICAL_STABILIZATION_MODE_ON
			: ANDROID_LENS_OPTICAL_STABILIZATION_MODE_OFF;
	resultMetadata->addEntry(ANDROID_LENS_OPTICAL_STABILIZATION_MODE,
				 value);

	value32 = ANDROID_SENSOR_TEST_PATTERN_MODE_OFF;
	resultMetadata->addEntry(ANDROID_SENSOR_TEST_PATTERN_MODE, value32);

	if (settings.getEntry(ANDROID_STATISTICS_FACE_DETECT_MODE, &entry))
		resultMetadata->addEntry(ANDROID_STATISTICS_FACE_DETECT_MODE,
					 entry.data.u8, 1);

	value = ANDROID_STATISTICS_LENS_SHADING_MAP_MODE_OFF;
	resultMetadata->addEntry(ANDROID_STATISTICS_LENS_SHADING_MAP_MODE,
				 value);

	value = ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE_OFF;
	resultMetadata->addEntry(ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE, value);

	value = ANDROID_STATISTICS_SCENE_FLICKER_NONE;
	resultMetadata->addEntry(ANDROID_STATISTICS_SCENE_FLICKER, value);

	value = ANDROID_NOISE_REDUCTION_MODE_OFF;
	resultMetadata->addEntry(ANDROID_NOISE_REDUCTION_MODE, value);

	/* 33.3 msec */
	const int64_t rolling_shutter_skew = 33300000;
	resultMetadata->addEntry(ANDROID_SENSOR_ROLLING_SHUTTER_SKEW,
				 rolling_shutter_skew);

	/* Add metadata tags reported by libcamera. */
	const int64_t timestamp = metadata.get(controls::SensorTimestamp).value_or(0);
	resultMetadata->addEntry(ANDROID_SENSOR_TIMESTAMP, timestamp);

	const auto &pipelineDepth = metadata.get(controls::draft::PipelineDepth);
	if (pipelineDepth)
		resultMetadata->addEntry(ANDROID_REQUEST_PIPELINE_DEPTH,
					 *pipelineDepth);

	const auto &exposureTime = metadata.get(controls::ExposureTime);
	if (exposureTime)
		resultMetadata->addEntry(ANDROID_SENSOR_EXPOSURE_TIME,
					 *exposureTime * 1000ULL);

	const auto &frameDuration = metadata.get(controls::FrameDuration);
	if (frameDuration)
		resultMetadata->addEntry(ANDROID_SENSOR_FRAME_DURATION,
					 *frameDuration * 1000);

	const auto &faceDetectRectangles =
		metadata.get(controls::draft::FaceDetectFaceRectangles);
	if (faceDetectRectangles) {
		std::vector<int32_t> flatRectangles;
		for (const Rectangle &rect : *faceDetectRectangles) {
			flatRectangles.push_back(rect.x);
			flatRectangles.push_back(rect.y);
			flatRectangles.push_back(rect.x + rect.width);
			flatRectangles.push_back(rect.y + rect.height);
		}
		resultMetadata->addEntry(
			ANDROID_STATISTICS_FACE_RECTANGLES, flatRectangles);
	}

	const auto &faceDetectFaceScores =
		metadata.get(controls::draft::FaceDetectFaceScores);
	if (faceDetectRectangles && faceDetectFaceScores) {
		if (faceDetectFaceScores->size() != faceDetectRectangles->size()) {
			LOG(HAL, Error) << "Pipeline returned wrong number of face scores; "
					<< "Expected: " << faceDetectRectangles->size()
					<< ", got: " << faceDetectFaceScores->size();
		}
		resultMetadata->addEntry(ANDROID_STATISTICS_FACE_SCORES,
					 *faceDetectFaceScores);
	}

	const auto &faceDetectFaceLandmarks =
		metadata.get(controls::draft::FaceDetectFaceLandmarks);
	if (faceDetectRectangles && faceDetectFaceLandmarks) {
		size_t expectedLandmarks = faceDetectRectangles->size() * 3;
		if (faceDetectFaceLandmarks->size() != expectedLandmarks) {
			LOG(HAL, Error) << "Pipeline returned wrong number of face landmarks; "
					<< "Expected: " << expectedLandmarks
					<< ", got: " << faceDetectFaceLandmarks->size();
		}

		std::vector<int32_t> androidLandmarks;
		for (const Point &landmark : *faceDetectFaceLandmarks) {
			androidLandmarks.push_back(landmark.x);
			androidLandmarks.push_back(landmark.y);
		}
		resultMetadata->addEntry(
			ANDROID_STATISTICS_FACE_LANDMARKS, androidLandmarks);
	}

	const auto &faceDetectFaceIds = metadata.get(controls::draft::FaceDetectFaceIds);
	if (faceDetectRectangles && faceDetectFaceIds) {
		if (faceDetectFaceIds->size() != faceDetectRectangles->size()) {
			LOG(HAL, Error) << "Pipeline returned wrong number of face ids; "
					<< "Expected: " << faceDetectRectangles->size()
					<< ", got: " << faceDetectFaceIds->size();
		}
		resultMetadata->addEntry(ANDROID_STATISTICS_FACE_IDS, *faceDetectFaceIds);
	}

	const auto &scalerCrop = metadata.get(controls::ScalerCrop);
	if (scalerCrop) {
		const Rectangle &crop = *scalerCrop;
		int32_t cropRect[] = {
			crop.x, crop.y, static_cast<int32_t>(crop.width),
			static_cast<int32_t>(crop.height),
		};
		resultMetadata->addEntry(ANDROID_SCALER_CROP_REGION, cropRect);
	}

	float zoomRatio = 1.0f;
	if (settings.getEntry(ANDROID_CONTROL_ZOOM_RATIO, &entry) && entry.count > 0)
		zoomRatio = entry.data.f[0];
	resultMetadata->addEntry(ANDROID_CONTROL_ZOOM_RATIO, zoomRatio);

	const auto &testPatternMode = metadata.get(controls::draft::TestPatternMode);
	if (testPatternMode)
		resultMetadata->addEntry(ANDROID_SENSOR_TEST_PATTERN_MODE,
					 *testPatternMode);

	/*
	 * Return the result metadata pack even is not valid: get() will return
	 * nullptr.
	 */
	if (!resultMetadata->isValid()) {
		LOG(HAL, Error) << "Failed to construct result metadata";
	}

	if (resultMetadata->resized()) {
		auto [entryCount, dataCount] = resultMetadata->usage();
		LOG(HAL, Info)
			<< "Result metadata resized: " << entryCount
			<< " entries and " << dataCount << " bytes used";
	}

	return resultMetadata;
}
