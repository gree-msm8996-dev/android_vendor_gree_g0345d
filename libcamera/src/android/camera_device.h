/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright (C) 2019, Google Inc.
 *
 * libcamera Android Camera Device
 */

#pragma once

#include <array>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

#include <hardware/camera3.h>

#include <libcamera/base/class.h>
#include <libcamera/base/log.h>
#include <libcamera/base/message.h>
#include <libcamera/base/mutex.h>

#include <libcamera/camera.h>
#include <libcamera/framebuffer.h>
#include <libcamera/geometry.h>
#include <libcamera/pixel_format.h>
#include <libcamera/request.h>
#include <libcamera/stream.h>

#include "camera_capabilities.h"
#include "camera_metadata.h"
#include "camera_stream.h"
#include "hal_framebuffer.h"
#include "jpeg/encoder.h"

class Camera3RequestDescriptor;
struct CameraConfigData;

class CameraDevice : protected libcamera::Loggable
{
public:
	static std::unique_ptr<CameraDevice> create(unsigned int id,
						    std::shared_ptr<libcamera::Camera> cam);
	~CameraDevice();

	int initialize(const CameraConfigData *cameraConfigData);

	int open(const hw_module_t *hardwareModule);
	void close();
	void flush();

	unsigned int id() const { return id_; }
	camera3_device_t *camera3Device() { return &camera3Device_; }
	const CameraCapabilities *capabilities() const { return &capabilities_; }
	const std::shared_ptr<libcamera::Camera> &camera() const { return camera_; }

	const std::string &maker() const { return maker_; }
	const std::string &model() const { return model_; }
	int facing() const { return facing_; }
	int orientation() const { return orientation_; }
	unsigned int maxJpegBufferSize() const;

	void setCallbacks(const camera3_callback_ops_t *callbacks);
	/*
	 * Module-level callbacks (camera_module_callbacks_t), needed for the
	 * torch_mode_status_change() notification. Owned by CameraHalManager.
	 */
	void setModuleCallbacks(const camera_module_callbacks_t *callbacks)
	{
		moduleCallbacks_ = callbacks;
	}
	const camera_metadata_t *getStaticMetadata();
	const camera_metadata_t *constructDefaultRequestSettings(int type);
	int configureStreams(camera3_stream_configuration_t *stream_list);
	int processCaptureRequest(camera3_capture_request_t *request);
	void requestComplete(libcamera::Request *request);
	void streamProcessingComplete(Camera3RequestDescriptor::StreamBuffer *bufferStream,
				      Camera3RequestDescriptor::Status status);

	/* Torch mode (camera_module_t::set_torch_mode). */
	int setTorchMode(bool enable);

protected:
	std::string logPrefix() const override;

private:
	LIBCAMERA_DISABLE_COPY_AND_MOVE(CameraDevice)

	CameraDevice(unsigned int id, std::shared_ptr<libcamera::Camera> camera);

	enum class State {
		Stopped,
		Flushing,
		Running,
	};

	void stop() LIBCAMERA_TSA_EXCLUDES(stateMutex_);
	void notifyTorchStatus(int status);
	bool shouldFireFlash(const CameraMetadata &settings, bool isStillCapture) const;

	std::shared_ptr<const native_handle_t>
	acquireBufferHandle(buffer_handle_t slot);
	std::unique_ptr<HALFrameBuffer>
	createFrameBuffer(const buffer_handle_t camera3buffer,
			  libcamera::PixelFormat pixelFormat,
			  const libcamera::Size &size);
	void abortRequest(Camera3RequestDescriptor *descriptor) const;
	bool isValidRequest(camera3_capture_request_t *request) const;
	void notifyShutter(uint32_t frameNumber, uint64_t timestamp);
	void notifyError(uint32_t frameNumber, camera3_stream_t *stream,
			 camera3_error_msg_code code) const;
	int processControls(Camera3RequestDescriptor *descriptor);
	libcamera::Rectangle getScalerCrop(const CameraMetadata &settings) const;
	void processLiveFrame(libcamera::Request *request);
	bool captureFullResJpeg(Camera3RequestDescriptor *descriptor,
				camera3_capture_request_t *camera3Request);
	void completeDescriptor(Camera3RequestDescriptor *descriptor)
		LIBCAMERA_TSA_EXCLUDES(descriptorsMutex_);
	void applyPreviewLetterbox(Camera3RequestDescriptor::StreamBuffer &buffer);
	void sendCaptureResults() LIBCAMERA_TSA_REQUIRES(descriptorsMutex_);
	void setBufferStatus(Camera3RequestDescriptor::StreamBuffer &buffer,
			     Camera3RequestDescriptor::Status status);
	std::unique_ptr<CameraMetadata> getResultMetadata(
		const Camera3RequestDescriptor &descriptor,
		const libcamera::ControlList *metadataOverride = nullptr);

	unsigned int id_;
	camera3_device_t camera3Device_;

	libcamera::Mutex stateMutex_; /* Protects access to the camera state. */
	State state_ LIBCAMERA_TSA_GUARDED_BY(stateMutex_);

	std::shared_ptr<libcamera::Camera> camera_;
	std::unique_ptr<libcamera::CameraConfiguration> config_;
	CameraCapabilities capabilities_;

	std::map<unsigned int, std::unique_ptr<CameraMetadata>> requestTemplates_;
	const camera3_callback_ops_t *callbacks_;
	const camera_module_callbacks_t *moduleCallbacks_ = nullptr; /* torch status notify */

	std::vector<CameraStream> streams_;

	libcamera::Mutex descriptorsMutex_ LIBCAMERA_TSA_ACQUIRED_AFTER(stateMutex_);
	std::queue<std::unique_ptr<Camera3RequestDescriptor>> descriptors_
		LIBCAMERA_TSA_GUARDED_BY(descriptorsMutex_);

	/*
	 * HAL-owned clones of the buffer handles delivered by the framework,
	 * indexed by the stable per-buffer slot pointer used by the camera
	 * service. Protects bufferHandles_.
	 */
	libcamera::Mutex bufferHandlesMutex_;
	std::map<const void *, std::shared_ptr<const native_handle_t>> bufferHandles_
		LIBCAMERA_TSA_GUARDED_BY(bufferHandlesMutex_);

	std::string maker_;
	std::string model_;

	int facing_;
	int orientation_;

	/* Torch / flash LED state. */
	bool flashAvailable_;
	bool opened_;
	bool torchOn_;
	bool cameraTorchOn_ = false;
	bool autoFlashRequired_ = false;
	float lastPreviewLuma_ = 128.0f;
	std::string flashLedPath_;

	CameraMetadata lastSettings_;

	/* Software AF / AE metering region state. */
	mutable std::mutex afMutex_;
	uint8_t afMode_ = ANDROID_CONTROL_AF_MODE_OFF;
	uint8_t afState_ = ANDROID_CONTROL_AF_STATE_INACTIVE;
	int32_t aeCompensationIndex_ = 0;
	bool aeRegionValid_ = false;
	bool awbRegionValid_ = false;
	bool afRegionValid_ = false;
	std::array<int32_t, 5> aeRegion_ = {};
	std::array<int32_t, 5> awbRegion_ = {};
	std::array<int32_t, 5> afRegion_ = {};
	float aeMeteringEv_ = 0.0f;
	float lensPosition_ = 3.03f;
	float lensPositionToSend_ = 3.03f;
	float lastSentLensPosition_ = -1.0f;
	bool lensControlAvailable_ = false;
	bool afScanPending_ = false;
	bool afScanActive_ = false;
	unsigned int afScanIndex_ = 0;
	unsigned int afScanFrames_ = 0;
	float afBestSharpness_ = 0.0f;
	float afBestPosition_ = 3.03f;
	unsigned int afStage_ = 0;
	unsigned int afDropCount_ = 0;
	float afFinePositions_[4] = {};
	unsigned int afFineCount_ = 0;
	uint32_t liveFrameCount_ = 0;

	/* Photo-mode preview letterbox: mask the live 4:3 preview buffer to the
	 * still-capture JPEG aspect ratio without touching the JPEG stream. */
	camera3_stream_t *previewLetterboxStream_ = nullptr;
	libcamera::Rectangle previewLetterboxContent_;

	/* On-demand full-resolution JPEG shutter capture (bypasses single-stream limit). */
	camera3_stream_t *fullResJpegStream_ = nullptr;
	libcamera::Size fullResJpegSize_;
	std::mutex fullResMutex_;
	std::condition_variable fullResCv_;
	bool fullResActive_ = false;
	bool fullResGotFrame_ = false;
	bool fullResFrameOk_ = false;
	libcamera::FrameBuffer *fullResCapturedBuf_ = nullptr;
};
