/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Copyright (C) 2021, Google Inc.
 *
 * Post Processor using libyuv
 */

#include "post_processor_yuv.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <dlfcn.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <atomic>
#include <thread>
#include <android/log.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cutils/native_handle.h>

#include <libyuv/scale.h>

#include <libcamera/base/log.h>

#include <libcamera/formats.h>
#include <libcamera/geometry.h>
#include <libcamera/pixel_format.h>

#include "libcamera/internal/formats.h"
#include "libcamera/internal/mapped_framebuffer.h"

using namespace libcamera;

LOG_DEFINE_CATEGORY(YUV)

namespace {

struct ScalePlan {
	uint32_t srcUnits = 0;
	uint32_t dstUnits = 0;
	uint32_t unitBytes = 0;
	uint32_t dstBytes = 0;
	uint32_t availBytes = 0;
	std::vector<uint32_t> map;
};

static ScalePlan makeScalePlan(uint32_t srcUnits, uint32_t dstUnits,
			       uint32_t unitBytes, uint32_t availBytes)
{
	ScalePlan plan;
	plan.srcUnits = srcUnits;
	plan.dstUnits = dstUnits;
	plan.unitBytes = unitBytes;
	plan.dstBytes = dstUnits * unitBytes;
	plan.availBytes = availBytes;
	if (!srcUnits || !dstUnits || !unitBytes)
		return plan;

	plan.map.resize(plan.dstBytes);
	for (uint32_t x = 0; x < plan.dstBytes; ++x) {
		const uint32_t unit = x / unitBytes;
		const uint32_t byteIn = x % unitBytes;
		uint32_t su = static_cast<uint32_t>(
			static_cast<uint64_t>(unit) * srcUnits / dstUnits);
		if (su >= srcUnits)
			su = srcUnits - 1;
		const uint32_t off = su * unitBytes + byteIn;
		plan.map[x] = off < availBytes ? off : (availBytes ? availBytes - 1 : 0);
	}
	return plan;
}

static inline void scaleRow(const uint8_t *src, uint8_t *dst,
			    const ScalePlan &plan, bool overlapOk)
{
	/* Common 1080p preview path: 1920 -> 1600 is an exact 6:5 reduction.
	 * Every 5 destination pixels/units are a contiguous copy from the
	 * source.  With a letterboxed row, adjacent rows overwrite any bytes
	 * past the row end, so wide overlapping stores are safe. */
	if (plan.unitBytes == 1 && plan.dstUnits % 5 == 0 &&
	    static_cast<uint64_t>(plan.srcUnits) * 5 ==
		    static_cast<uint64_t>(plan.dstUnits) * 6 &&
	    (overlapOk || plan.availBytes >= plan.srcUnits)) {
		const uint32_t groups = plan.dstUnits / 5;
		if (overlapOk) {
			for (uint32_t g = 0; g < groups; ++g) {
				const uint8_t *sp = src + static_cast<size_t>(g) * 6;
				uint8_t *dp = dst + static_cast<size_t>(g) * 5;
				uint64_t q;
				memcpy(&q, sp, 8);
				memcpy(dp, &q, 8);
			}
			return;
		}
		for (uint32_t g = 0; g < groups; ++g) {
			const uint8_t *sp = src + static_cast<size_t>(g) * 6;
			uint8_t *dp = dst + static_cast<size_t>(g) * 5;
			uint32_t w;
			memcpy(&w, sp, 4);
			memcpy(dp, &w, 4);
			dp[4] = sp[4];
		}
		return;
	}
	if (plan.unitBytes == 2 && plan.dstUnits % 5 == 0 &&
	    static_cast<uint64_t>(plan.srcUnits) * 5 ==
		    static_cast<uint64_t>(plan.dstUnits) * 6 &&
	    (overlapOk || plan.availBytes >= static_cast<uint32_t>(plan.srcUnits) * 2)) {
		const uint32_t groups = plan.dstUnits / 5;
		if (overlapOk) {
			for (uint32_t g = 0; g < groups; ++g) {
				const uint8_t *sp = src + static_cast<size_t>(g) * 12;
				uint8_t *dp = dst + static_cast<size_t>(g) * 10;
				uint64_t q0, q1;
				memcpy(&q0, sp, 8);
				memcpy(&q1, sp + 8, 8);
				memcpy(dp, &q0, 8);
				memcpy(dp + 8, &q1, 8);
			}
			return;
		}
		for (uint32_t g = 0; g < groups; ++g) {
			const uint8_t *sp = src + static_cast<size_t>(g) * 12;
			uint8_t *dp = dst + static_cast<size_t>(g) * 10;
			uint64_t q;
			uint16_t h;
			memcpy(&q, sp, 8);
			memcpy(&h, sp + 8, 2);
			memcpy(dp, &q, 8);
			memcpy(dp + 8, &h, 2);
		}
		return;
	}
	const uint32_t *m = plan.map.data();
	const uint32_t n = plan.dstBytes;
	for (uint32_t x = 0; x < n; ++x)
		dst[x] = src[m[x]];
}


#if defined(__ANDROID__)

struct MesaApi {
	void *eglLib = nullptr, *glesLib = nullptr;
	decltype(&::eglGetProcAddress) eglGetProcAddress = nullptr;
	decltype(&::eglGetDisplay) eglGetDisplay = nullptr;
	decltype(&::eglInitialize) eglInitialize = nullptr;
	decltype(&::eglBindAPI) eglBindAPI = nullptr;
	decltype(&::eglChooseConfig) eglChooseConfig = nullptr;
	decltype(&::eglCreateContext) eglCreateContext = nullptr;
	decltype(&::eglDestroyContext) eglDestroyContext = nullptr;
	decltype(&::eglMakeCurrent) eglMakeCurrent = nullptr;
	decltype(&::eglGetError) eglGetError = nullptr;
	decltype(&::glCreateShader) glCreateShader = nullptr;
	decltype(&::glShaderSource) glShaderSource = nullptr;
	decltype(&::glCompileShader) glCompileShader = nullptr;
	decltype(&::glGetShaderiv) glGetShaderiv = nullptr;
	decltype(&::glGetShaderInfoLog) glGetShaderInfoLog = nullptr;
	decltype(&::glDeleteShader) glDeleteShader = nullptr;
	decltype(&::glCreateProgram) glCreateProgram = nullptr;
	decltype(&::glAttachShader) glAttachShader = nullptr;
	decltype(&::glLinkProgram) glLinkProgram = nullptr;
	decltype(&::glGetProgramiv) glGetProgramiv = nullptr;
	decltype(&::glGetProgramInfoLog) glGetProgramInfoLog = nullptr;
	decltype(&::glDeleteProgram) glDeleteProgram = nullptr;
	decltype(&::glGetString) glGetString = nullptr;
	decltype(&::glGenTextures) glGenTextures = nullptr;
	decltype(&::glDeleteTextures) glDeleteTextures = nullptr;
	decltype(&::glGenFramebuffers) glGenFramebuffers = nullptr;
	decltype(&::glDeleteFramebuffers) glDeleteFramebuffers = nullptr;
	decltype(&::glActiveTexture) glActiveTexture = nullptr;
	decltype(&::glBindTexture) glBindTexture = nullptr;
	decltype(&::glTexParameteri) glTexParameteri = nullptr;
	decltype(&::glBindFramebuffer) glBindFramebuffer = nullptr;
	decltype(&::glFramebufferTexture2D) glFramebufferTexture2D = nullptr;
	decltype(&::glCheckFramebufferStatus) glCheckFramebufferStatus = nullptr;
	decltype(&::glViewport) glViewport = nullptr;
	decltype(&::glUseProgram) glUseProgram = nullptr;
	decltype(&::glUniform1i) glUniform1i = nullptr;
	decltype(&::glUniform4f) glUniform4f = nullptr;
	decltype(&::glUniform2i) glUniform2i = nullptr;
	decltype(&::glTexImage2D) glTexImage2D = nullptr;
	decltype(&::glTexSubImage2D) glTexSubImage2D = nullptr;
	decltype(&::glGetUniformLocation) glGetUniformLocation = nullptr;
	decltype(&::glDrawArrays) glDrawArrays = nullptr;
	decltype(&::glFinish) glFinish = nullptr;
	decltype(&::glGenVertexArrays) glGenVertexArrays = nullptr;
	decltype(&::glDeleteVertexArrays) glDeleteVertexArrays = nullptr;
	decltype(&::glBindVertexArray) glBindVertexArray = nullptr;
	decltype(&::glGetError) glGetError = nullptr;
	bool loaded = false;

	MesaApi()
	{
		eglLib = dlopen("/vendor/lib64/egl/libEGL_mesa.so", RTLD_NOW | RTLD_LOCAL);
		glesLib = dlopen("/vendor/lib64/egl/libGLESv2_mesa.so", RTLD_NOW | RTLD_LOCAL);
		if (!eglLib || !glesLib)
			return;
#define LD_EGL(fn) eglGetProcAddress = reinterpret_cast<decltype(eglGetProcAddress)>(dlsym(eglLib, "eglGetProcAddress")); \
		fn = reinterpret_cast<decltype(fn)>(dlsym(eglLib, #fn))
		eglGetProcAddress = reinterpret_cast<decltype(eglGetProcAddress)>(dlsym(eglLib, "eglGetProcAddress"));
#define LD_E(fn) fn = reinterpret_cast<decltype(fn)>(dlsym(eglLib, #fn))
#define LD_G(fn) fn = reinterpret_cast<decltype(fn)>(dlsym(glesLib, #fn))
		LD_E(eglGetDisplay); LD_E(eglInitialize); LD_E(eglBindAPI);
		LD_E(eglChooseConfig); LD_E(eglCreateContext); LD_E(eglDestroyContext);
		LD_E(eglMakeCurrent); LD_E(eglGetError);
		LD_G(glCreateShader); LD_G(glShaderSource); LD_G(glCompileShader); LD_G(glGetShaderiv);
		LD_G(glGetShaderInfoLog); LD_G(glDeleteShader); LD_G(glCreateProgram); LD_G(glAttachShader);
		LD_G(glLinkProgram); LD_G(glGetProgramiv); LD_G(glGetProgramInfoLog); LD_G(glDeleteProgram);
		LD_G(glGetString); LD_G(glGenTextures); LD_G(glDeleteTextures); LD_G(glGenFramebuffers);
		LD_G(glDeleteFramebuffers); LD_G(glActiveTexture); LD_G(glBindTexture); LD_G(glTexParameteri);
		LD_G(glBindFramebuffer); LD_G(glFramebufferTexture2D); LD_G(glCheckFramebufferStatus);
		LD_G(glViewport); LD_G(glUseProgram); LD_G(glUniform1i); LD_G(glUniform4f); LD_G(glUniform2i);
		LD_G(glTexImage2D); LD_G(glTexSubImage2D);
		LD_G(glGetUniformLocation); LD_G(glDrawArrays); LD_G(glFinish);
		LD_G(glGenVertexArrays); LD_G(glDeleteVertexArrays); LD_G(glBindVertexArray);
		LD_G(glGetError);
#undef LD_E
#undef LD_G
		loaded = eglGetDisplay && eglInitialize && eglCreateContext && eglMakeCurrent &&
			 glCreateShader && glDrawArrays && glFinish;
	}
};
static MesaApi &mesaApi()
{
	static MesaApi api;
	return api;
}

struct GpuCtx {
	EGLDisplay dpy = EGL_NO_DISPLAY;
	EGLContext ctx = EGL_NO_CONTEXT;
	GLuint progY = 0, progUV = 0;
	GLuint vao = 0;
	GLuint tex[4] = {};
	GLuint fbo[2] = {};
	uint32_t uvW = 0, uvH = 0;
	bool ok = false;
	EGLImageKHR (*pEglCreateImageKHR)(EGLDisplay, EGLContext, EGLenum, EGLClientBuffer, const EGLint *) = nullptr;
	EGLBoolean (*pEglDestroyImageKHR)(EGLDisplay, EGLImageKHR) = nullptr;
	void (*pGlEGLImageTargetTexture2DOES)(GLenum, void *) = nullptr;

	GpuCtx();
	~GpuCtx();
	GLuint compile(GLenum type, const char *src);
	GLuint link(const char *vs, const char *fs);
};

static EGLDisplay sharedGpuDisplay()
{
	static EGLDisplay dpy = EGL_NO_DISPLAY;
	static std::once_flag once;
	std::call_once(once, []() {
		auto getPlatform = reinterpret_cast<EGLDisplay (*)(EGLenum, void *, const EGLint *)>(
			mesaApi().eglGetProcAddress("eglGetPlatformDisplayEXT"));
		if (getPlatform)
			dpy = getPlatform(0x31DD, nullptr, nullptr);
		if (dpy == EGL_NO_DISPLAY)
			dpy = mesaApi().eglGetDisplay(EGL_DEFAULT_DISPLAY);
		EGLint maj = 0, min = 0;
		if (dpy == EGL_NO_DISPLAY || !mesaApi().eglInitialize(dpy, &maj, &min)) {
			dpy = EGL_NO_DISPLAY;
			return;
		}
		mesaApi().eglBindAPI(EGL_OPENGL_ES_API);
	});
	return dpy;
}

static const char *kGpuVs = R"GLSL(#version 300 es
precision highp float;
const vec2 pos[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
void main() { gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0); }
)GLSL";

static const char *kGpuFsY = R"GLSL(#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec4 uCrop;
uniform ivec2 uOutSize;
out float fragY;
void main() {
	vec2 t = gl_FragCoord.xy / vec2(uOutSize);
	fragY = texture(uSrc, uCrop.xy + t * uCrop.zw).r;
}
)GLSL";

static const char *kGpuFsUV = R"GLSL(#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec4 uCrop;
uniform ivec2 uOutSize;
out vec2 fragUV;
void main() {
	vec2 t = gl_FragCoord.xy / vec2(uOutSize);
	fragUV = texture(uSrc, uCrop.xy + t * uCrop.zw).rg;
}
)GLSL";

GLuint GpuCtx::compile(GLenum type, const char *src)
{
	GLuint sh = mesaApi().glCreateShader(type);
	mesaApi().glShaderSource(sh, 1, &src, nullptr);
	mesaApi().glCompileShader(sh);
	GLint ok = 0;
	mesaApi().glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[512] = {};
		mesaApi().glGetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
		__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "compile failed: %s", log);
		mesaApi().glDeleteShader(sh);
		return 0;
	}
	return sh;
}

GLuint GpuCtx::link(const char *vs, const char *fs)
{
	GLuint v = compile(GL_VERTEX_SHADER, vs);
	GLuint f = compile(GL_FRAGMENT_SHADER, fs);
	if (!v || !f) {
		if (v) mesaApi().glDeleteShader(v);
		if (f) mesaApi().glDeleteShader(f);
		return 0;
	}
	GLuint p = mesaApi().glCreateProgram();
	mesaApi().glAttachShader(p, v);
	mesaApi().glAttachShader(p, f);
	mesaApi().glLinkProgram(p);
	mesaApi().glDeleteShader(v);
	mesaApi().glDeleteShader(f);
	GLint ok = 0;
	mesaApi().glGetProgramiv(p, GL_LINK_STATUS, &ok);
	if (!ok) {
		char log[512] = {};
		mesaApi().glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
		__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "link failed: %s", log);
		mesaApi().glDeleteProgram(p);
		return 0;
	}
	return p;
}

GpuCtx::GpuCtx()
{
	dpy = sharedGpuDisplay();
	if (dpy == EGL_NO_DISPLAY) {
		__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "no EGL display");
		return;
	}
	pEglCreateImageKHR = reinterpret_cast<decltype(pEglCreateImageKHR)>(
		mesaApi().eglGetProcAddress("eglCreateImageKHR"));
	pEglDestroyImageKHR = reinterpret_cast<decltype(pEglDestroyImageKHR)>(
		mesaApi().eglGetProcAddress("eglDestroyImageKHR"));
	pGlEGLImageTargetTexture2DOES = reinterpret_cast<decltype(pGlEGLImageTargetTexture2DOES)>(
		mesaApi().eglGetProcAddress("glEGLImageTargetTexture2DOES"));
	if (!pEglCreateImageKHR || !pEglDestroyImageKHR || !pGlEGLImageTargetTexture2DOES) {
		__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "missing dmabuf EGL extensions");
		return;
	}
	const EGLint cfgAttr[] = { EGL_RENDERABLE_TYPE, 0x40 /* EGL_OPENGL_ES3_BIT */, EGL_NONE };
	EGLConfig cfg = nullptr;
	EGLint ncfg = 0;
	if (!mesaApi().eglChooseConfig(dpy, cfgAttr, &cfg, 1, &ncfg) || ncfg < 1)
		cfg = nullptr;
	const EGLint ctxAttr[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
	ctx = mesaApi().eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttr);
	if (ctx == EGL_NO_CONTEXT || !mesaApi().eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
		__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "context failed err=0x%x", mesaApi().eglGetError());
		if (ctx != EGL_NO_CONTEXT)
			mesaApi().eglDestroyContext(dpy, ctx);
		ctx = EGL_NO_CONTEXT;
		return;
	}
	progY = link(kGpuVs, kGpuFsY);
	progUV = link(kGpuVs, kGpuFsUV);
	if (!progY || !progUV) {
		ok = false;
		return;
	}
	if (mesaApi().glGenVertexArrays && mesaApi().glBindVertexArray) {
		mesaApi().glGenVertexArrays(1, &vao);
		mesaApi().glBindVertexArray(vao);
	}
	const char *renderer = reinterpret_cast<const char *>(mesaApi().glGetString(GL_RENDERER));
	__android_log_print(ANDROID_LOG_INFO, "GPUSCL", "context ready: %s", renderer ? renderer : "?");
	ok = true;
}

GpuCtx::~GpuCtx()
{
	if (dpy != EGL_NO_DISPLAY && ctx != EGL_NO_CONTEXT) {
		mesaApi().eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx);
		if (progY) mesaApi().glDeleteProgram(progY);
		if (progUV) mesaApi().glDeleteProgram(progUV);
		if (vao && mesaApi().glDeleteVertexArrays)
			mesaApi().glDeleteVertexArrays(1, &vao);
		if (mesaApi().glDeleteTextures && (tex[0] || tex[1] || tex[2] || tex[3]))
			mesaApi().glDeleteTextures(4, tex);
		if (mesaApi().glDeleteFramebuffers && (fbo[0] || fbo[1]))
			mesaApi().glDeleteFramebuffers(2, fbo);
		mesaApi().eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		mesaApi().eglDestroyContext(dpy, ctx);
	}
}

void syncDmaBuf(const FrameBuffer &buf, uint64_t flags);

static EGLImageKHR gpuImportDmabuf(GpuCtx &g, int fd, uint32_t off,
				   uint32_t w, uint32_t h, uint32_t pitch, EGLint fourcc)
{
	if (fd < 0 || (off & 4095))
		return EGL_NO_IMAGE_KHR;
	const EGLint attr[] = {
		EGL_WIDTH, static_cast<EGLint>(w),
		EGL_HEIGHT, static_cast<EGLint>(h),
		EGL_LINUX_DRM_FOURCC_EXT, fourcc,
		EGL_DMA_BUF_PLANE0_FD_EXT, fd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, static_cast<EGLint>(off),
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(pitch),
		EGL_NONE,
	};
	return g.pEglCreateImageKHR(g.dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT,
				     nullptr, attr);
}

bool gpuScale(const FrameBuffer &source, const CameraBuffer &destination,
	      int fdDst, uint32_t srcOffX, uint32_t srcOffY,
	      uint32_t srcCropW, uint32_t srcCropH,
	      uint32_t dstW, uint32_t dstH,
	      uint32_t srcStride0, uint32_t srcStride1,
	      uint32_t dstStride0, uint32_t dstStride1,
	      uint32_t srcFullW, uint32_t srcFullH)
{
	thread_local GpuCtx g;
	if (!g.ok)
		return false;
	if (source.planes().size() < 2 || fdDst < 0)
		return false;
	const auto &py = source.planes()[0];
	const auto &puv = source.planes()[1];
	const uint32_t dstOffY = destination.offset(0);
	const uint32_t dstOffUV = destination.offset(1);
	const int fdY = py.fd.get();
	const int fdUV = puv.fd.get();
	if (fdY < 0 || fdUV < 0 || (dstOffY & 4095) || (dstOffUV & 4095))
		return false;
	if (!srcFullW || !srcFullH)
		return false;
	const float cropX = static_cast<float>(srcOffX) / srcFullW;
	const float cropY = static_cast<float>(srcOffY) / srcFullH;
	const float cropW = static_cast<float>(srcCropW) / srcFullW;
	const float cropH = static_cast<float>(srcCropH) / srcFullH;

	{
		static bool logOnce = false;
		if (!logOnce) {
			logOnce = true;
			__android_log_print(ANDROID_LOG_INFO, "GPUSCL",
				"sizes dst off/size=%u/%u %u/%u len=%lld src off/size=%u/%u %u/%u len=%lld",
				dstOffY, destination.size(0), dstOffUV, destination.size(1),
				(long long)lseek(fdDst, 0, SEEK_END), py.offset, source.planes()[0].length,
				puv.offset, source.planes()[1].length, (long long)lseek(fdY, 0, SEEK_END));
		}
	}
	MappedFrameBuffer sourceMapped(&source, MappedFrameBuffer::MapFlag::Read);
	if (!sourceMapped.isValid())
		return false;
	const uint8_t *srcUVData = sourceMapped.planes()[1].data();
	syncDmaBuf(source, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
	EGLImageKHR imgSY = gpuImportDmabuf(g, fdY, py.offset, srcFullW, srcFullH, srcStride0, 0x20203852 /* R8 */);
	EGLImageKHR imgDY = gpuImportDmabuf(g, fdDst, dstOffY, dstW, dstH, dstStride0, 0x20203852);
	EGLImageKHR imgDUV = gpuImportDmabuf(g, fdDst, dstOffUV, dstW / 2, dstH / 2, dstStride1, 0x38385247);
	if (imgSY == EGL_NO_IMAGE_KHR ||
	    imgDY == EGL_NO_IMAGE_KHR || imgDUV == EGL_NO_IMAGE_KHR) {
		static bool logged = false;
		if (!logged) {
			logged = true;
			__android_log_print(ANDROID_LOG_ERROR, "GPUSCL",
				"import fail %d%d%d src(%ux%u off=%u/%u fd=%d/%d p=%u/%u) dst(%ux%u off=%u/%u fd=%d p=%u/%u)",
				imgSY == EGL_NO_IMAGE_KHR, imgDY == EGL_NO_IMAGE_KHR,
				imgDUV == EGL_NO_IMAGE_KHR,
				srcFullW, srcFullH, py.offset, puv.offset, fdY, fdUV,
				srcStride0, srcStride1, dstW, dstH, dstOffY, dstOffUV,
				fdDst, dstStride0, dstStride1);
		}
		goto fail_import;
	}
	{
		GLuint *tex = g.tex;
		GLuint *fbo = g.fbo;
		if (!tex[0]) {
			mesaApi().glGenTextures(4, tex);
			mesaApi().glGenFramebuffers(2, fbo);
			/* tex[1] is a regular sampled texture, others are EGLImage
			 * targets. Set immutable sampling params once. */
			for (int i = 0; i < 4; i++) {
				mesaApi().glActiveTexture(GL_TEXTURE0);
				mesaApi().glBindTexture(GL_TEXTURE_2D, tex[i]);
				mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
				mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
				mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
				mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			}
		}
		auto bindImage = [&](int idx, EGLImageKHR img) {
			mesaApi().glActiveTexture(GL_TEXTURE0);
			mesaApi().glBindTexture(GL_TEXTURE_2D, tex[idx]);
			g.pGlEGLImageTargetTexture2DOES(GL_TEXTURE_2D, img);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		};
		bindImage(0, imgSY);
		bindImage(2, imgDY);
		bindImage(3, imgDUV);
		const uint32_t uvW = srcFullW / 2, uvH = srcFullH / 2;
		mesaApi().glActiveTexture(GL_TEXTURE0);
		mesaApi().glBindTexture(GL_TEXTURE_2D, tex[1]);
		if (g.uvW != uvW || g.uvH != uvH) {
			mesaApi().glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8,
					       static_cast<GLsizei>(uvW),
					       static_cast<GLsizei>(uvH), 0,
					       GL_RG, GL_UNSIGNED_BYTE, nullptr);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			mesaApi().glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			g.uvW = uvW; g.uvH = uvH;
		}
		mesaApi().glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
					  static_cast<GLsizei>(uvW),
					  static_cast<GLsizei>(uvH),
					  GL_RG, GL_UNSIGNED_BYTE, srcUVData);

		bool complete = true;
		mesaApi().glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
		mesaApi().glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[2], 0);
		complete &= mesaApi().glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
		mesaApi().glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
		mesaApi().glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[3], 0);
		complete &= mesaApi().glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
		if (!complete) {
			static bool loggedFbo = false;
			if (!loggedFbo) {
				loggedFbo = true;
				__android_log_print(ANDROID_LOG_ERROR, "GPUSCL", "FBO incomplete %ux%u -> %ux%u",
					srcFullW, srcFullH, dstW, dstH);
			}
		} else {
			if (g.vao)
				mesaApi().glBindVertexArray(g.vao);
			if (mesaApi().glGetError)
				(void)mesaApi().glGetError();
			/* Y pass */
			mesaApi().glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
			mesaApi().glViewport(0, 0, dstW, dstH);
			mesaApi().glUseProgram(g.progY);
			mesaApi().glActiveTexture(GL_TEXTURE0);
			mesaApi().glBindTexture(GL_TEXTURE_2D, tex[0]);
			mesaApi().glUniform1i(mesaApi().glGetUniformLocation(g.progY, "uSrc"), 0);
			mesaApi().glUniform4f(mesaApi().glGetUniformLocation(g.progY, "uCrop"), cropX, cropY, cropW, cropH);
			mesaApi().glUniform2i(mesaApi().glGetUniformLocation(g.progY, "uOutSize"), dstW, dstH);
			mesaApi().glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			/* UV pass */
			mesaApi().glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
			mesaApi().glViewport(0, 0, dstW / 2, dstH / 2);
			mesaApi().glUseProgram(g.progUV);
			mesaApi().glActiveTexture(GL_TEXTURE0);
			mesaApi().glBindTexture(GL_TEXTURE_2D, tex[1]);
			mesaApi().glUniform1i(mesaApi().glGetUniformLocation(g.progUV, "uSrc"), 0);
			mesaApi().glUniform4f(mesaApi().glGetUniformLocation(g.progUV, "uCrop"), cropX, cropY, cropW, cropH);
			mesaApi().glUniform2i(mesaApi().glGetUniformLocation(g.progUV, "uOutSize"), dstW / 2, dstH / 2);
			mesaApi().glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
			mesaApi().glFinish();
			if (mesaApi().glGetError) {
				static bool loggedGlErr = false;
				GLenum glErr = mesaApi().glGetError();
				if (glErr && !loggedGlErr) {
					loggedGlErr = true;
					__android_log_print(ANDROID_LOG_ERROR, "GPUSCL",
						"draw gl error=0x%x vao=%u", glErr, g.vao);
				}
			}
		}
		mesaApi().glBindFramebuffer(GL_FRAMEBUFFER, 0);
		g.pEglDestroyImageKHR(g.dpy, imgSY);
		g.pEglDestroyImageKHR(g.dpy, imgDY);
		g.pEglDestroyImageKHR(g.dpy, imgDUV);
		syncDmaBuf(source, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		if (complete)
			return true;
		return false;
	}
fail_import:
	syncDmaBuf(source, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	if (imgSY != EGL_NO_IMAGE_KHR) g.pEglDestroyImageKHR(g.dpy, imgSY);
	if (imgDY != EGL_NO_IMAGE_KHR) g.pEglDestroyImageKHR(g.dpy, imgDY);
	if (imgDUV != EGL_NO_IMAGE_KHR) g.pEglDestroyImageKHR(g.dpy, imgDUV);
	return false;
}
#endif

void syncDmaBuf(const FrameBuffer &buf, uint64_t flags)
{
	int lastFd = -1;
	struct dma_buf_sync sync = { .flags = flags };
	for (const FrameBuffer::Plane &plane : buf.planes()) {
		int fd = plane.fd.get();
		if (fd < 0 || fd == lastFd)
			continue;
		ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
		lastFd = fd;
	}
}

void syncNativeHandle(const native_handle_t *handle, uint64_t flags)
{
	if (!handle)
		return;
	int lastFd = -1;
	struct dma_buf_sync sync = { .flags = flags };
	for (int i = 0; i < handle->numFds; ++i) {
		int fd = handle->data[i];
		if (fd < 0 || fd == lastFd)
			continue;
		ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
		lastFd = fd;
	}
}

} /* namespace */

int PostProcessorYuv::configure(const StreamConfiguration &inCfg,
				const StreamConfiguration &outCfg)
{
	if (inCfg.pixelFormat != outCfg.pixelFormat) {
		LOG(YUV, Error) << "Pixel format conversion is not supported"
				<< " (from " << inCfg.pixelFormat
				<< " to " << outCfg.pixelFormat << ")";
		return -EINVAL;
	}

	if (inCfg.size.isNull() || outCfg.size.isNull()) {
		LOG(YUV, Error) << "Invalid zero size"
				<< " (from " << inCfg.size
				<< " to " << outCfg.size << ")";
		return -EINVAL;
	}

	if (inCfg.pixelFormat != formats::NV12) {
		LOG(YUV, Error) << "Unsupported format " << inCfg.pixelFormat
				<< " (only NV12 is supported)";
		return -EINVAL;
	}

	calculateLengths(inCfg, outCfg);
	return 0;
}

void PostProcessorYuv::process(Camera3RequestDescriptor::StreamBuffer *streamBuffer)
{
	const FrameBuffer &source = *streamBuffer->srcBuffer;
	CameraBuffer *destination = streamBuffer->dstBuffer.get();

	if (!isValidBuffers(source, *destination)) {
		processComplete.emit(streamBuffer, PostProcessor::Status::Error);
		return;
	}

	const uint32_t dstStride0 = destination->stride(0)
					    ? destination->stride(0)
					    : destinationStride_[0];
	const uint32_t dstStride1 = destination->stride(1)
					    ? destination->stride(1)
					    : destinationStride_[1];

	/*
	 * Preserve the source aspect ratio: when the processed stream is a
	 * different aspect than the mapped Android output (for example a 16:9
	 * video stream mapped to a 4:3 preview surface), centre-crop the source
	 * instead of stretching the whole frame.  The offset pointers keep the
	 * original plane strides so no extra copy is needed.
	 */
	uint32_t srcWidth = sourceSize_.width;
	uint32_t srcHeight = sourceSize_.height;
	uint32_t srcOffsetX = 0;
	uint32_t srcOffsetY = 0;
	const uint32_t dstWidth = destinationSize_.width;
	const uint32_t dstHeight = destinationSize_.height;
	bool letterbox = false;
	uint32_t contentHeight = 0;
	uint32_t contentTop = 0;
	if (srcWidth && srcHeight && dstWidth && dstHeight) {
		const uint64_t srcAspect = static_cast<uint64_t>(srcWidth) * dstHeight;
		const uint64_t dstAspect = static_cast<uint64_t>(dstWidth) * srcHeight;
		if (srcAspect > dstAspect) {
			/*
			 * Source is wider than the destination (e.g. the 16:9
			 * sensor mode feeding CameraX's 4:3 preview stream).
			 * Fit the full source width and letterbox top/bottom
			 * instead of cropping the sides: cropping here narrows
			 * the horizontal field of view for 1080p/4K while
			 * 480p/720p use the full 4:3 sensor readout.
			 */
			letterbox = true;
			uint32_t h = static_cast<uint32_t>(
				(static_cast<uint64_t>(dstWidth) * srcHeight +
				 srcWidth / 2) / srcWidth) & ~1u;
			h = std::clamp(h, 2u, dstHeight & ~1u);
			contentHeight = h;
			contentTop = ((dstHeight - h) / 2) & ~1u;
		} else if (srcAspect < dstAspect) {
			/* Source is narrower: keep full width, center-crop height. */
			uint32_t cropHeight = static_cast<uint32_t>(
				(static_cast<uint64_t>(srcWidth) * dstHeight + dstWidth / 2) / dstWidth) & ~1u;
			cropHeight = std::clamp(cropHeight, 2u, srcHeight & ~1u);
			srcOffsetY = ((srcHeight - cropHeight) / 2) & ~1u;
			srcHeight = cropHeight;
		}
	}


	bool usedGpu = false;
#if defined(__ANDROID__)
	{
		const native_handle_t *dstHandle = streamBuffer->ownedBuffer.get();
		const int fdDst = (dstHandle && dstHandle->numFds >= 1) ? dstHandle->data[0] : -1;
		static const bool allowGpuScale = false; /* CPU NEON avoids GPU contention */
		if (allowGpuScale)
			usedGpu = gpuScale(source, *destination, fdDst,
					   srcOffsetX, srcOffsetY, srcWidth, srcHeight,
					   dstWidth, dstHeight,
					   sourceStride_[0], sourceStride_[1],
					   dstStride0, dstStride1,
					   sourceSize_.width, sourceSize_.height);
	}
#endif
	if (usedGpu) {
		processComplete.emit(streamBuffer, PostProcessor::Status::Success);
		return;
	}

	syncDmaBuf(source, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
	syncNativeHandle(streamBuffer->ownedBuffer.get(),
			 DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);

	const MappedFrameBuffer sourceMapped(&source, MappedFrameBuffer::MapFlag::Read);
	if (!sourceMapped.isValid()) {
		syncNativeHandle(streamBuffer->ownedBuffer.get(),
				 DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		syncDmaBuf(source, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		LOG(YUV, Error) << "Failed to mmap camera frame buffer";
		processComplete.emit(streamBuffer, PostProcessor::Status::Error);
		return;
	}

	const uint8_t *srcY = sourceMapped.planes()[0].data() +
			      static_cast<size_t>(srcOffsetY) * sourceStride_[0] + srcOffsetX;
	const uint8_t *srcUV = sourceMapped.planes()[1].data() +
			       static_cast<size_t>(srcOffsetY / 2) * sourceStride_[1] + srcOffsetX;
	uint8_t *dstY = destination->plane(0).data();
	uint8_t *dstUV = destination->plane(1).data();
	const uint32_t dstUVH = dstHeight / 2;
	const uint32_t srcUVH = srcHeight / 2;
	const ScalePlan planY = makeScalePlan(srcWidth, dstWidth, 1,
					       sourceStride_[0] - srcOffsetX);
	const ScalePlan planUV = makeScalePlan(srcWidth / 2, dstWidth / 2, 2,
						sourceStride_[1] - srcOffsetX);
	if (letterbox) {
		const uint32_t bottom = contentTop + contentHeight;
		for (uint32_t y = 0; y < contentTop; ++y)
			memset(dstY + static_cast<size_t>(y) * dstStride0, 16, dstWidth);
		for (uint32_t y = contentTop; y < bottom; ++y) {
			const uint32_t cy = y - contentTop;
			const uint32_t sy = static_cast<uint32_t>(
				static_cast<uint64_t>(cy) * srcHeight / contentHeight);
			scaleRow(srcY + static_cast<size_t>(sy) * sourceStride_[0],
				 dstY + static_cast<size_t>(y) * dstStride0, planY, true);
		}
		for (uint32_t y = bottom; y < dstHeight; ++y)
			memset(dstY + static_cast<size_t>(y) * dstStride0, 16, dstWidth);

		const uint32_t uvTop = contentTop / 2;
		const uint32_t uvContentH = contentHeight / 2;
		const uint32_t uvBottom = uvTop + uvContentH;
		for (uint32_t y = 0; y < uvTop; ++y)
			memset(dstUV + static_cast<size_t>(y) * dstStride1, 128, dstWidth);
		for (uint32_t y = uvTop; y < uvBottom; ++y) {
			const uint32_t cy = y - uvTop;
			const uint32_t sy = static_cast<uint32_t>(
				static_cast<uint64_t>(cy) * srcUVH / uvContentH);
			scaleRow(srcUV + static_cast<size_t>(sy) * sourceStride_[1],
				 dstUV + static_cast<size_t>(y) * dstStride1, planUV, true);
		}
		for (uint32_t y = uvBottom; y < dstUVH; ++y)
			memset(dstUV + static_cast<size_t>(y) * dstStride1, 128, dstWidth);
	} else {
		for (uint32_t y = 0; y < dstHeight; ++y) {
			const uint32_t sy = static_cast<uint32_t>(static_cast<uint64_t>(y) * srcHeight / dstHeight);
			scaleRow(srcY + static_cast<size_t>(sy) * sourceStride_[0],
				 dstY + static_cast<size_t>(y) * dstStride0, planY, false);
		}
		for (uint32_t y = 0; y < dstUVH; ++y) {
			const uint32_t sy = static_cast<uint32_t>(static_cast<uint64_t>(y) * srcUVH / dstUVH);
			scaleRow(srcUV + static_cast<size_t>(sy) * sourceStride_[1],
				 dstUV + static_cast<size_t>(y) * dstStride1, planUV, false);
		}
	}
	syncNativeHandle(streamBuffer->ownedBuffer.get(),
			 DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
	syncDmaBuf(source, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	processComplete.emit(streamBuffer, PostProcessor::Status::Success);
}

bool PostProcessorYuv::isValidBuffers(const FrameBuffer &source,
				      const CameraBuffer &destination) const
{
	if (source.planes().size() != 2) {
		LOG(YUV, Error) << "Invalid number of source planes: "
				<< source.planes().size();
		return false;
	}
	if (destination.numPlanes() != 2) {
		LOG(YUV, Error) << "Invalid number of destination planes: "
				<< destination.numPlanes();
		return false;
	}

	if (source.planes()[0].length < sourceLength_[0] ||
	    source.planes()[1].length < sourceLength_[1]) {
		LOG(YUV, Error)
			<< "The source planes lengths are too small, actual size: {"
			<< source.planes()[0].length << ", "
			<< source.planes()[1].length
			<< "}, expected size: {"
			<< sourceLength_[0] << ", "
			<< sourceLength_[1] << "}";
		return false;
	}

	const uint32_t dstStride0 = destination.stride(0)
					    ? destination.stride(0)
					    : destinationStride_[0];
	const uint32_t dstStride1 = destination.stride(1)
					    ? destination.stride(1)
					    : destinationStride_[1];
	const size_t minDst0 = static_cast<size_t>(dstStride0) * destinationSize_.height;
	const size_t minDst1 = static_cast<size_t>(dstStride1) * ((destinationSize_.height + 1) / 2);

	if (destination.plane(0).size() < minDst0 ||
	    destination.plane(1).size() < minDst1) {
		LOG(YUV, Error)
			<< "The destination planes lengths are too small, actual size: {"
			<< destination.plane(0).size() << ", "
			<< destination.plane(1).size()
			<< "}, expected size: {"
			<< minDst0 << ", "
			<< minDst1 << "}";
		return false;
	}

	return true;
}

void PostProcessorYuv::calculateLengths(const StreamConfiguration &inCfg,
					const StreamConfiguration &outCfg)
{
	sourceSize_ = inCfg.size;
	destinationSize_ = outCfg.size;

	const PixelFormatInfo &nv12Info = PixelFormatInfo::info(formats::NV12);
	for (unsigned int i = 0; i < 2; i++) {
		sourceStride_[i] = inCfg.stride;
		destinationStride_[i] = nv12Info.stride(destinationSize_.width, i, 1);

		sourceLength_[i] = nv12Info.planeSize(sourceSize_.height, i,
						      sourceStride_[i]);
		destinationLength_[i] = nv12Info.planeSize(destinationSize_.height, i,
							   destinationStride_[i]);
	}
}
