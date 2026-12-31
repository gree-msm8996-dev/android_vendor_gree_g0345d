/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Adreno 530 / GLES 3.0 GPU shader soft ISP backend (runtime dlopen).
 * Shares process-wide EGLDisplay safely across camera switches and supports
 * zero-copy dmabuf render targets (EGL_EXT_image_dma_buf_import) with
 * automatic fallback to glReadPixels and DebayerCpu.
 */

#pragma once

#include <stdint.h>
#include <pthread.h>
#include "libcamera/internal/software_isp/debayer_params.h"

namespace libcamera {

class DebayerGles
{
public:
	DebayerGles();
	~DebayerGles();

	bool isDisabled() const { return disabled_; }
	bool isInitialized() const { return initialized_; }

	/*
	 * Processes RAW10 CSI2P frame into NV12/NV21.
	 * If outFdY >= 0, attempts zero-copy dmabuf FBO rendering directly into
	 * (outFdY, outOffY) and (outFdUV, outOffUV) without glReadPixels or CPU mmap.
	 * Falls back to glReadPixels into (yuvY, yuvUV) if dmabuf import fails.
	 * Returns true if output buffer is completely written.
	 */
	bool process(const uint8_t *rawData, unsigned int rawStride,
		     unsigned int inW, unsigned int inH,
		     unsigned int srcX, unsigned int srcY,
		     unsigned int srcW, unsigned int srcH,
		     unsigned int outW, unsigned int outH,
		     int bayerPhaseX, int bayerPhaseY,
		     bool swapCbCr, bool ccmEnabled, bool swapRB,
		     const DebayerParams &params,
		     int outFdY, unsigned int outOffY,
		     int outFdUV, unsigned int outOffUV,
		     uint8_t *yuvY, uint8_t *yuvUV, unsigned int outStride,
		     bool *usedZeroCopy = nullptr);

private:
	bool initGL();
	void cleanupGL();
	void createContextObjects();
	bool ensureTargets(unsigned int inStride, unsigned int inH,
			   unsigned int rgbW, unsigned int rgbH,
			   unsigned int outW, unsigned int outH);
	unsigned int compileShader(unsigned int type, const char *src);
	unsigned int linkProgram(const char *vsSrc, const char *fsSrc);
	void fail(const char *stage, int err);

	void *eglDisplay_ = nullptr; /* borrowed process-wide singleton */
	void *eglContext_ = nullptr;
	pthread_t ownerThread_ {};
	bool hasOwner_ = false;

	bool initialized_ = false;
	bool disabled_ = false;
	bool dmabufOutOk_ = true;

	unsigned int progRgb_ = 0;
	unsigned int progY_ = 0;
	unsigned int progUV_ = 0;
	unsigned int vao_ = 0;

	unsigned int texRaw_ = 0;
	unsigned int texLut_ = 0;
	unsigned int texLsc_ = 0;
	unsigned int texCcm_ = 0;
	unsigned int texRgb_ = 0;
	unsigned int texY_ = 0;
	unsigned int texUV_ = 0;
	unsigned int texDmabufY_ = 0;
	unsigned int texDmabufUV_ = 0;

	unsigned int fboRgb_ = 0;
	unsigned int fboY_ = 0;
	unsigned int fboUV_ = 0;
	unsigned int fboDmabufY_ = 0;
	unsigned int fboDmabufUV_ = 0;

	unsigned int rawAllocW_ = 0;
	unsigned int rawAllocH_ = 0;
	unsigned int rgbAllocW_ = 0;
	unsigned int rgbAllocH_ = 0;
	unsigned int outAllocW_ = 0;
	unsigned int outAllocH_ = 0;

	unsigned int perfCount_ = 0;
	int64_t perfTimeNs_ = 0;
};

} /* namespace libcamera */
