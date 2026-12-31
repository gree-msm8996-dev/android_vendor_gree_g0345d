/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Adreno 530 / GLES 3.0 GPU shader soft ISP backend (runtime dlopen).
 * - Process-wide singleton EGLDisplay (safe across Cam 0 <-> Cam 1 switches).
 * - Bit-exact 256x3 RGBA16I CCM lookup tables + 256x1 RGBA8 LUT.
 * - Zero-copy dmabuf FBO output via EGL_EXT_image_dma_buf_import + fallback.
 */

#include "debayer_gles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <sys/ioctl.h>
#include <mutex>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#include <sys/system_properties.h>
#define EGL_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DebayerGles", __VA_ARGS__)
#define EGL_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DebayerGles", __VA_ARGS__)
#else
#include <cstdio>
#define EGL_LOGI(...) do { fprintf(stderr, "[DebayerGles] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#define EGL_LOGE(...) do { fprintf(stderr, "[DebayerGles ERR] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#endif

namespace libcamera {

using EGLDisplay = void *;
using EGLConfig = void *;
using EGLContext = void *;
using EGLSurface = void *;
using EGLImageKHR = void *;
using EGLClientBuffer = void *;
using EGLint = int32_t;
using EGLBoolean = unsigned int;
using EGLenum = unsigned int;

static constexpr EGLDisplay kEglNoDisplay = nullptr;
static constexpr EGLContext kEglNoContext = nullptr;
static constexpr EGLSurface kEglNoSurface = nullptr;
static constexpr EGLImageKHR kEglNoImage = nullptr;
static constexpr EGLint kEglNone = 0x3038;
static constexpr EGLint kEglRedSize = 0x3024;
static constexpr EGLint kEglGreenSize = 0x3023;
static constexpr EGLint kEglBlueSize = 0x3022;
static constexpr EGLint kEglAlphaSize = 0x3021;
static constexpr EGLint kEglRenderableType = 0x3040;
static constexpr EGLint kEglOpenglEs3Bit = 0x00000040;
static constexpr EGLint kEglContextClientVersion = 0x3098;
static constexpr EGLint kEglOpenglEsApi = 0x30A0;
static constexpr EGLenum kEglPlatformSurfacelessMesa = 0x31DD;

/* EGL_EXT_image_dma_buf_import */
static constexpr EGLenum kEglLinuxDmaBufExt = 0x3270;
static constexpr EGLint kEglWidth = 0x3057;
static constexpr EGLint kEglHeight = 0x3056;
static constexpr EGLint kEglLinuxDrmFourccExt = 0x3271;
static constexpr EGLint kEglDmaBufPlane0FdExt = 0x3272;
static constexpr EGLint kEglDmaBufPlane0OffsetExt = 0x3273;
static constexpr EGLint kEglDmaBufPlane0PitchExt = 0x3274;
static constexpr EGLint kDrmFormatR8 = 0x20203852;   /* 'R8  ' */
static constexpr EGLint kDrmFormatGR88 = 0x38385247; /* 'GR88' */

using GLuint = unsigned int;
using GLint = int;
using GLsizei = int;
using GLenum = unsigned int;
using GLboolean = unsigned char;
using GLchar = char;

static constexpr GLenum kGlVertexShader = 0x8B31;
static constexpr GLenum kGlFragmentShader = 0x8B30;
static constexpr GLenum kGlCompileStatus = 0x8B81;
static constexpr GLenum kGlLinkStatus = 0x8B82;
static constexpr GLenum kGlTexture2D = 0x0DE1;
static constexpr GLenum kGlTexture0 = 0x84C0;
static constexpr GLenum kGlTexture1 = 0x84C1;
static constexpr GLenum kGlTexture2 = 0x84C2;
static constexpr GLenum kGlTexture3 = 0x84C3;
static constexpr GLenum kGlTextureMinFilter = 0x2801;
static constexpr GLenum kGlTextureMagFilter = 0x2800;
static constexpr GLenum kGlTextureWrapS = 0x2802;
static constexpr GLenum kGlTextureWrapT = 0x2803;
static constexpr GLenum kGlNearest = 0x2600;
static constexpr GLenum kGlLinear = 0x2601;
static constexpr GLenum kGlClampToEdge = 0x812F;
static constexpr GLenum kGlUnpackAlignment = 0x0CF5;
static constexpr GLenum kGlUnpackRowLength = 0x0CF2;
static constexpr GLenum kGlPackAlignment = 0x0D05;
static constexpr GLenum kGlPackRowLength = 0x0D02;
static constexpr GLenum kGlR8UI = 0x8232;
static constexpr GLenum kGlRedInteger = 0x8D94;
static constexpr GLenum kGlRgba16I = 0x8D88;
static constexpr GLenum kGlRgbaInteger = 0x8D99;
static constexpr GLenum kGlShort = 0x1402;
static constexpr GLenum kGlUnsignedByte = 0x1401;
static constexpr GLenum kGlFloat = 0x1406;
static constexpr GLenum kGlR8 = 0x8229;
static constexpr GLenum kGlRed = 0x1903;
static constexpr GLenum kGlRg8 = 0x822B;
static constexpr GLenum kGlRg = 0x8227;
static constexpr GLenum kGlRgba8 = 0x8058;
static constexpr GLenum kGlRgba = 0x1908;
static constexpr GLenum kGlRgb = 0x1907;
static constexpr GLenum kGlRgb32F = 0x8815;
static constexpr GLenum kGlFramebuffer = 0x8D40;
static constexpr GLenum kGlColorAttachment0 = 0x8CE0;
static constexpr GLenum kGlFramebufferComplete = 0x8CD5;
static constexpr GLenum kGlTriangleStrip = 0x0005;
static constexpr GLenum kGlRenderer = 0x1F01;
static constexpr GLenum kGlVersion = 0x1F02;

struct SharedGL {
	std::mutex mutex;
	bool attempted = false;
	bool ok = false;
	void *eglLib = nullptr;
	void *glesLib = nullptr;
	EGLDisplay display = kEglNoDisplay;
	EGLConfig config = nullptr;
	EGLint maj = 0, min = 0;

	EGLDisplay (*eglGetDisplay)(void *) = nullptr;
	EGLDisplay (*eglGetPlatformDisplayEXT)(EGLenum, void *, const EGLint *) = nullptr;
	void *(*eglGetProcAddress)(const char *) = nullptr;
	EGLBoolean (*eglInitialize)(EGLDisplay, EGLint *, EGLint *) = nullptr;
	EGLBoolean (*eglBindAPI)(EGLenum) = nullptr;
	EGLBoolean (*eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *) = nullptr;
	EGLContext (*eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *) = nullptr;
	EGLBoolean (*eglDestroyContext)(EGLDisplay, EGLContext) = nullptr;
	EGLBoolean (*eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext) = nullptr;
	EGLint (*eglGetError)(void) = nullptr;
	EGLImageKHR (*eglCreateImageKHR)(EGLDisplay, EGLContext, EGLenum, EGLClientBuffer, const EGLint *) = nullptr;
	EGLBoolean (*eglDestroyImageKHR)(EGLDisplay, EGLImageKHR) = nullptr;
	void (*glEGLImageTargetTexture2DOES)(GLenum, void *) = nullptr;

	const unsigned char *(*glGetString)(GLenum) = nullptr;
	GLenum (*glGetError)(void) = nullptr;
	void (*glPixelStorei)(GLenum, GLint) = nullptr;
	void (*glViewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
	void (*glActiveTexture)(GLenum) = nullptr;
	void (*glGenTextures)(GLsizei, GLuint *) = nullptr;
	void (*glDeleteTextures)(GLsizei, const GLuint *) = nullptr;
	void (*glBindTexture)(GLenum, GLuint) = nullptr;
	void (*glTexParameteri)(GLenum, GLenum, GLint) = nullptr;
	void (*glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *) = nullptr;
	void (*glTexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *) = nullptr;
	void (*glGenFramebuffers)(GLsizei, GLuint *) = nullptr;
	void (*glDeleteFramebuffers)(GLsizei, const GLuint *) = nullptr;
	void (*glBindFramebuffer)(GLenum, GLuint) = nullptr;
	void (*glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
	GLenum (*glCheckFramebufferStatus)(GLenum) = nullptr;
	void (*glGenVertexArrays)(GLsizei, GLuint *) = nullptr;
	void (*glDeleteVertexArrays)(GLsizei, const GLuint *) = nullptr;
	void (*glBindVertexArray)(GLuint) = nullptr;
	GLuint (*glCreateShader)(GLenum) = nullptr;
	void (*glDeleteShader)(GLuint) = nullptr;
	void (*glShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *) = nullptr;
	void (*glCompileShader)(GLuint) = nullptr;
	void (*glGetShaderiv)(GLuint, GLenum, GLint *) = nullptr;
	void (*glGetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *) = nullptr;
	GLuint (*glCreateProgram)(void) = nullptr;
	void (*glDeleteProgram)(GLuint) = nullptr;
	void (*glAttachShader)(GLuint, GLuint) = nullptr;
	void (*glLinkProgram)(GLuint) = nullptr;
	void (*glGetProgramiv)(GLuint, GLenum, GLint *) = nullptr;
	void (*glGetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *) = nullptr;
	void (*glUseProgram)(GLuint) = nullptr;
	GLint (*glGetUniformLocation)(GLuint, const GLchar *) = nullptr;
	void (*glUniform1i)(GLint, GLint) = nullptr;
	void (*glUniform1f)(GLint, float) = nullptr;
	void (*glUniform2i)(GLint, GLint, GLint) = nullptr;
	void (*glUniform4f)(GLint, float, float, float, float) = nullptr;
	void (*glUniformMatrix3fv)(GLint, GLsizei, GLboolean, const float *) = nullptr;
	void (*glDrawArrays)(GLenum, GLint, GLsizei) = nullptr;
	void (*glReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *) = nullptr;
	void (*glFinish)(void) = nullptr;
};

static SharedGL &sharedGL()
{
	static SharedGL s;
	return s;
}

static bool ensureSharedDisplay()
{
	SharedGL &g = sharedGL();
	std::lock_guard<std::mutex> lock(g.mutex);
	if (g.attempted)
		return g.ok;
	g.attempted = true;

	g.eglLib = dlopen("/vendor/lib64/egl/libEGL_mesa.so", RTLD_NOW | RTLD_LOCAL);
	if (!g.eglLib)
		g.eglLib = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
	g.glesLib = dlopen("/vendor/lib64/egl/libGLESv2_mesa.so", RTLD_NOW | RTLD_LOCAL);
	if (!g.glesLib)
		g.glesLib = dlopen("libGLESv2.so", RTLD_NOW | RTLD_LOCAL);
	if (!g.eglLib || !g.glesLib) {
		EGL_LOGE("dlopen libEGL/libGLESv2 failed");
		return false;
	}

#define LOAD_EGL(fn) g.fn = reinterpret_cast<decltype(g.fn)>(dlsym(g.eglLib, #fn))
#define LOAD_GL(fn)  g.fn = reinterpret_cast<decltype(g.fn)>(dlsym(g.glesLib, #fn))
	LOAD_EGL(eglGetDisplay);
	LOAD_EGL(eglGetProcAddress);
	LOAD_EGL(eglInitialize);
	LOAD_EGL(eglBindAPI);
	LOAD_EGL(eglChooseConfig);
	LOAD_EGL(eglCreateContext);
	LOAD_EGL(eglDestroyContext);
	LOAD_EGL(eglMakeCurrent);
	LOAD_EGL(eglGetError);

	LOAD_GL(glGetString);
	LOAD_GL(glGetError);
	LOAD_GL(glPixelStorei);
	LOAD_GL(glViewport);
	LOAD_GL(glActiveTexture);
	LOAD_GL(glGenTextures);
	LOAD_GL(glDeleteTextures);
	LOAD_GL(glBindTexture);
	LOAD_GL(glTexParameteri);
	LOAD_GL(glTexImage2D);
	LOAD_GL(glTexSubImage2D);
	LOAD_GL(glGenFramebuffers);
	LOAD_GL(glDeleteFramebuffers);
	LOAD_GL(glBindFramebuffer);
	LOAD_GL(glFramebufferTexture2D);
	LOAD_GL(glCheckFramebufferStatus);
	LOAD_GL(glGenVertexArrays);
	LOAD_GL(glDeleteVertexArrays);
	LOAD_GL(glBindVertexArray);
	LOAD_GL(glCreateShader);
	LOAD_GL(glDeleteShader);
	LOAD_GL(glShaderSource);
	LOAD_GL(glCompileShader);
	LOAD_GL(glGetShaderiv);
	LOAD_GL(glGetShaderInfoLog);
	LOAD_GL(glCreateProgram);
	LOAD_GL(glDeleteProgram);
	LOAD_GL(glAttachShader);
	LOAD_GL(glLinkProgram);
	LOAD_GL(glGetProgramiv);
	LOAD_GL(glGetProgramInfoLog);
	LOAD_GL(glUseProgram);
	LOAD_GL(glGetUniformLocation);
	LOAD_GL(glUniform1i);
	LOAD_GL(glUniform1f);
	LOAD_GL(glUniform2i);
	LOAD_GL(glUniform4f);
	LOAD_GL(glUniformMatrix3fv);
	LOAD_GL(glDrawArrays);
	LOAD_GL(glReadPixels);
	LOAD_GL(glFinish);
#undef LOAD_EGL
#undef LOAD_GL

	if (!g.eglInitialize || !g.eglCreateContext || !g.glCreateProgram ||
	    !g.glGenVertexArrays || !g.glTexSubImage2D || !g.glUniform1f) {
		EGL_LOGE("dlsym required EGL/GLES symbols failed");
		return false;
	}

	if (g.eglGetProcAddress) {
		g.eglGetPlatformDisplayEXT =
			reinterpret_cast<decltype(g.eglGetPlatformDisplayEXT)>(
				g.eglGetProcAddress("eglGetPlatformDisplayEXT"));
		g.eglCreateImageKHR =
			reinterpret_cast<decltype(g.eglCreateImageKHR)>(
				g.eglGetProcAddress("eglCreateImageKHR"));
		g.eglDestroyImageKHR =
			reinterpret_cast<decltype(g.eglDestroyImageKHR)>(
				g.eglGetProcAddress("eglDestroyImageKHR"));
		g.glEGLImageTargetTexture2DOES =
			reinterpret_cast<decltype(g.glEGLImageTargetTexture2DOES)>(
				g.eglGetProcAddress("glEGLImageTargetTexture2DOES"));
	}

	if (g.eglGetPlatformDisplayEXT)
		g.display = g.eglGetPlatformDisplayEXT(kEglPlatformSurfacelessMesa, nullptr, nullptr);
	if (g.display == kEglNoDisplay)
		g.display = g.eglGetDisplay(nullptr);
	if (g.display == kEglNoDisplay) {
		EGL_LOGE("eglGetDisplay failed (err=0x%x)", g.eglGetError());
		return false;
	}

	if (!g.eglInitialize(g.display, &g.maj, &g.min)) {
		EGL_LOGE("eglInitialize failed (err=0x%x)", g.eglGetError());
		return false;
	}
	if (!g.eglBindAPI(kEglOpenglEsApi)) {
		EGL_LOGE("eglBindAPI failed (err=0x%x)", g.eglGetError());
		return false;
	}

	const EGLint cfgAttr1[] = {
		kEglRenderableType, kEglOpenglEs3Bit,
		kEglNone,
	};
	EGLint numCfg = 0;
	if (!g.eglChooseConfig(g.display, cfgAttr1, &g.config, 1, &numCfg) || numCfg < 1) {
		g.config = nullptr; /* EGL_NO_CONFIG_KHR fallback for surfaceless Mesa */
	}

	g.ok = true;
	EGL_LOGI("Shared headless EGL %d.%d ready (dmabuf_ext=%d)",
		 g.maj, g.min,
		 (g.eglCreateImageKHR && g.eglDestroyImageKHR && g.glEGLImageTargetTexture2DOES) ? 1 : 0);
	return true;
}

static const char *kVsFullscreen = R"(#version 300 es
precision highp float;
const vec2 pos[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
);
void main() {
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
)";

static const char *kFsRgb = R"(#version 300 es
precision highp float;
precision highp usampler2D;
precision highp isampler2D;

uniform usampler2D uRaw;
uniform sampler2D uLut;
uniform mat3 uCcm;
uniform sampler2D uLsc;
uniform ivec2 uInSize;
uniform ivec2 uWinOff;
uniform ivec2 uOutSize;
uniform ivec2 uPhase;
uniform vec4 uLscMap;
uniform int uUseCcm;
uniform int uUseLsc;
uniform float uBlackLevel;
uniform int uSwapRB;

out vec4 fragColor;

float rawAt(ivec2 p) {
    p = clamp(p, ivec2(0), uInSize - ivec2(1));
    int bx = (p.x >> 2) * 5 + (p.x & 3);
    return float(texelFetch(uRaw, ivec2(bx, p.y), 0).r);
}

int bayerCh(ivec2 p) {
    int rx = (p.x + uPhase.x) & 1;
    int ry = (p.y + uPhase.y) & 1;
    if (ry == 0) return rx == 0 ? 0 : 1;
    return rx == 0 ? 1 : 2;
}

void main() {
    ivec2 op = ivec2(gl_FragCoord.xy);
    ivec2 p = op + uWinOff;
    int ch = bayerCh(p);

    float c  = rawAt(p);
    float l  = rawAt(p + ivec2(-1,  0));
    float r  = rawAt(p + ivec2( 1,  0));
    float u  = rawAt(p + ivec2( 0, -1));
    float d  = rawAt(p + ivec2( 0,  1));
    /* Fetch the four diagonal samples once.  Every 2x2 Bayer quad contains
     * R, B and two G fragments, so branching over channels executes both
     * diagonal-fetch paths on SIMD GPUs and doubles raw fetches. */
    float ul = rawAt(p + ivec2(-1, -1));
    float ur = rawAt(p + ivec2( 1, -1));
    float dl = rawAt(p + ivec2(-1,  1));
    float dr = rawAt(p + ivec2( 1,  1));
    float cross = 0.25 * (l + r + u + d);
    float diag = 0.25 * (ul + ur + dl + dr);

    vec3 rgb;
    if (ch == 0) {
        rgb = vec3(c, cross, diag);
    } else if (ch == 2) {
        rgb = vec3(diag, cross, c);
    } else {
        int ry = (p.y + uPhase.y) & 1;
        if (ry == 0)
            rgb = vec3(0.5 * (l + r), c, 0.5 * (u + d));
        else
            rgb = vec3(0.5 * (u + d), c, 0.5 * (l + r));
    }

    if (uUseLsc != 0) {
        vec2 luv = uLscMap.xy +
                   ((vec2(p) + 0.5) / vec2(uInSize)) * uLscMap.zw;
        vec3 g = texture(uLsc, luv).rgb * 2.0; /* 8-bit normalized gain/2 */
        vec3 ri = clamp(rgb + 0.5, vec3(0.0), vec3(255.0));
        vec3 v = max(ri - vec3(uBlackLevel), vec3(0.0));
        rgb = clamp(v * g + vec3(uBlackLevel), 0.0, 255.0);
    }

    if (uSwapRB != 0)
        rgb = rgb.bgr;

    ivec3 ri = clamp(ivec3(rgb + 0.5), ivec3(0), ivec3(255));

    if (uUseCcm != 0) {
        vec3 v = max(rgb - vec3(uBlackLevel), vec3(0.0));
        vec3 c = v.r * uCcm[0] + v.g * uCcm[1] + v.b * uCcm[2];
        ivec3 idx = clamp(ivec3(c + 0.5), ivec3(0), ivec3(255));
        float rr = texelFetch(uLut, ivec2(idx.r, 0), 0).a;
        float gg = texelFetch(uLut, ivec2(idx.g, 0), 0).a;
        float bb = texelFetch(uLut, ivec2(idx.b, 0), 0).a;
        fragColor = vec4(rr, gg, bb, 1.0);
    } else {
        float rr = texelFetch(uLut, ivec2(ri.r, 0), 0).r;
        float gg = texelFetch(uLut, ivec2(ri.g, 0), 0).g;
        float bb = texelFetch(uLut, ivec2(ri.b, 0), 0).b;
        fragColor = vec4(rr, gg, bb, 1.0);
    }
}
)";

static const char *kFsY = R"(#version 300 es
precision highp float;
uniform sampler2D uRgb;
uniform ivec2 uOutSize;
out float fragY;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 uv = (vec2(p) + 0.5) / vec2(uOutSize);
    vec3 c = texture(uRgb, uv).rgb * 255.0;
    fragY = clamp((77.0 * c.r + 150.0 * c.g + 29.0 * c.b + 128.0) / 65280.0, 0.0, 1.0);
}
)";

static const char *kFsUV = R"(#version 300 es
precision highp float;
uniform sampler2D uRgb;
uniform ivec2 uOutSize;
uniform int uSwapCbCr;
out vec2 fragUV;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) * 2;
    vec2 uv = (vec2(p) + 1.0) / vec2(uOutSize);
    vec3 c = texture(uRgb, uv).rgb * 255.0;
    float u = ((-43.0 * c.r - 85.0 * c.g + 128.0 * c.b + 128.0) / 256.0 + 128.0) / 255.0;
    float v = ((128.0 * c.r - 107.0 * c.g - 21.0 * c.b + 128.0) / 256.0 + 128.0) / 255.0;
    vec2 o = clamp(vec2(u, v), 0.0, 1.0);
    fragUV = (uSwapCbCr != 0) ? vec2(o.y, o.x) : o;
}
)";

DebayerGles::DebayerGles()
{
#ifdef __ANDROID__
	char prop[PROP_VALUE_MAX] = {};
	if (__system_property_get("persist.vendor.libcamera.gpu_isp", prop) > 0 &&
	    prop[0] == '0') {
		EGL_LOGI("Disabled via persist.vendor.libcamera.gpu_isp=0");
		disabled_ = true;
	}
#endif
}

DebayerGles::~DebayerGles()
{
	cleanupGL();
}

void DebayerGles::fail(const char *stage, int err)
{
	EGL_LOGE("GPU soft ISP disabled at %s (err=0x%x); falling back to DebayerCpu", stage, err);
	disabled_ = true;
	cleanupGL();
}

void DebayerGles::cleanupGL()
{
	SharedGL &g = sharedGL();
	if (eglDisplay_ && eglContext_ && g.ok) {
		g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, eglContext_);
		if (progRgb_) g.glDeleteProgram(progRgb_);
		if (progY_) g.glDeleteProgram(progY_);
		if (progUV_) g.glDeleteProgram(progUV_);
		GLuint texs[] = { texRaw_, texLut_, texLsc_, texCcm_, texRgb_, texY_, texUV_, texDmabufY_, texDmabufUV_ };
		g.glDeleteTextures(9, texs);
		GLuint fbos[] = { fboRgb_, fboY_, fboUV_, fboDmabufY_, fboDmabufUV_ };
		g.glDeleteFramebuffers(5, fbos);
		if (vao_) g.glDeleteVertexArrays(1, &vao_);
		g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, kEglNoContext);
		g.eglDestroyContext(eglDisplay_, eglContext_);
	}
	/* NEVER call eglTerminate() on the shared process-wide EGLDisplay! */
	progRgb_ = progY_ = progUV_ = vao_ = 0;
	texRaw_ = texLut_ = texLsc_ = texCcm_ = texRgb_ = texY_ = texUV_ = texDmabufY_ = texDmabufUV_ = 0;
	fboRgb_ = fboY_ = fboUV_ = fboDmabufY_ = fboDmabufUV_ = 0;
	eglContext_ = nullptr;
	eglDisplay_ = nullptr;
	rawAllocW_ = rawAllocH_ = outAllocW_ = outAllocH_ = 0;
	initialized_ = false;
}

unsigned int DebayerGles::compileShader(unsigned int type, const char *src)
{
	SharedGL &g = sharedGL();
	GLuint sh = g.glCreateShader(type);
	g.glShaderSource(sh, 1, &src, nullptr);
	g.glCompileShader(sh);
	GLint ok = 0;
	g.glGetShaderiv(sh, kGlCompileStatus, &ok);
	if (!ok) {
		char log[512] = {};
		g.glGetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
		EGL_LOGE("Shader compile failed: %s", log);
		g.glDeleteShader(sh);
		return 0;
	}
	return sh;
}

unsigned int DebayerGles::linkProgram(const char *vsSrc, const char *fsSrc)
{
	SharedGL &g = sharedGL();
	GLuint vs = compileShader(kGlVertexShader, vsSrc);
	GLuint fs = compileShader(kGlFragmentShader, fsSrc);
	if (!vs || !fs) {
		if (vs) g.glDeleteShader(vs);
		if (fs) g.glDeleteShader(fs);
		return 0;
	}
	GLuint prog = g.glCreateProgram();
	g.glAttachShader(prog, vs);
	g.glAttachShader(prog, fs);
	g.glLinkProgram(prog);
	g.glDeleteShader(vs);
	g.glDeleteShader(fs);
	GLint ok = 0;
	g.glGetProgramiv(prog, kGlLinkStatus, &ok);
	if (!ok) {
		char log[512] = {};
		g.glGetProgramInfoLog(prog, sizeof(log) - 1, nullptr, log);
		EGL_LOGE("Program link failed: %s", log);
		g.glDeleteProgram(prog);
		return 0;
	}
	return prog;
}

void DebayerGles::createContextObjects()
{
	SharedGL &g = sharedGL();
	g.glGenVertexArrays(1, &vao_);
	g.glBindVertexArray(vao_);
	GLuint fbos[5] = {};
	g.glGenFramebuffers(5, fbos);
	fboRgb_ = fbos[0]; fboY_ = fbos[1]; fboUV_ = fbos[2];
	fboDmabufY_ = fbos[3]; fboDmabufUV_ = fbos[4];
	rgbAllocW_ = rgbAllocH_ = outAllocW_ = outAllocH_ = 0;
}

bool DebayerGles::initGL()
{
	if (initialized_)
		return true;
	if (disabled_)
		return false;

	if (!ensureSharedDisplay()) {
		fail("ensureSharedDisplay", -1);
		return false;
	}

	SharedGL &g = sharedGL();
	eglDisplay_ = g.display;

	const EGLint ctxAttr[] = { kEglContextClientVersion, 3, kEglNone };
	eglContext_ = g.eglCreateContext(eglDisplay_, g.config, kEglNoContext, ctxAttr);
	if (!eglContext_) {
		fail("eglCreateContext", g.eglGetError());
		return false;
	}
	if (!g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, eglContext_)) {
		fail("eglMakeCurrent(surfaceless)", g.eglGetError());
		return false;
	}

	const char *renderer = reinterpret_cast<const char *>(g.glGetString(kGlRenderer));
	const char *version = reinterpret_cast<const char *>(g.glGetString(kGlVersion));
	EGL_LOGI("Context ready | %s | %s",
		 renderer ? renderer : "?", version ? version : "?");

	progRgb_ = linkProgram(kVsFullscreen, kFsRgb);
	progY_ = linkProgram(kVsFullscreen, kFsY);
	progUV_ = linkProgram(kVsFullscreen, kFsUV);
	if (!progRgb_ || !progY_ || !progUV_) {
		fail("link shaders", g.glGetError());
		return false;
	}

	createContextObjects();

	GLuint texs[9] = {};
	g.glGenTextures(9, texs);
	texRaw_ = texs[0]; texLut_ = texs[1]; texLsc_ = texs[2];
	texCcm_ = texs[3]; texRgb_ = texs[4]; texY_ = texs[5]; texUV_ = texs[6];
	texDmabufY_ = texs[7]; texDmabufUV_ = texs[8];

	auto cfgTex = [&](GLuint t, GLint filter) {
		g.glBindTexture(kGlTexture2D, t);
		g.glTexParameteri(kGlTexture2D, kGlTextureMinFilter, filter);
		g.glTexParameteri(kGlTexture2D, kGlTextureMagFilter, filter);
		g.glTexParameteri(kGlTexture2D, kGlTextureWrapS, kGlClampToEdge);
		g.glTexParameteri(kGlTexture2D, kGlTextureWrapT, kGlClampToEdge);
	};
	cfgTex(texRaw_, kGlNearest);
	cfgTex(texLut_, kGlNearest);
	cfgTex(texLsc_, kGlLinear);
	cfgTex(texCcm_, kGlNearest);
	cfgTex(texRgb_, kGlLinear);
	cfgTex(texY_, kGlNearest);
	cfgTex(texUV_, kGlNearest);
	cfgTex(texDmabufY_, kGlNearest);
	cfgTex(texDmabufUV_, kGlNearest);

	g.glBindTexture(kGlTexture2D, texLut_);
	g.glTexImage2D(kGlTexture2D, 0, kGlRgba8, 256, 1, 0, kGlRgba, kGlUnsignedByte, nullptr);

	g.glBindTexture(kGlTexture2D, texCcm_);
	g.glTexImage2D(kGlTexture2D, 0, kGlRgba16I, 256, 3, 0, kGlRgbaInteger, kGlShort, nullptr);

	dmabufOutOk_ = (g.eglCreateImageKHR && g.eglDestroyImageKHR && g.glEGLImageTargetTexture2DOES);
	initialized_ = true;
	return true;
}

bool DebayerGles::ensureTargets(unsigned int inStride, unsigned int inH,
			       unsigned int rgbW, unsigned int rgbH,
			       unsigned int outW, unsigned int outH)
{
	SharedGL &g = sharedGL();
	if (rawAllocW_ != inStride || rawAllocH_ != inH) {
		g.glBindTexture(kGlTexture2D, texRaw_);
		g.glTexImage2D(kGlTexture2D, 0, kGlR8UI, inStride, inH, 0,
			       kGlRedInteger, kGlUnsignedByte, nullptr);
		rawAllocW_ = inStride;
		rawAllocH_ = inH;
	}
	if (rgbAllocW_ != rgbW || rgbAllocH_ != rgbH) {
		g.glBindTexture(kGlTexture2D, texRgb_);
		g.glTexImage2D(kGlTexture2D, 0, kGlRgba8, rgbW, rgbH, 0,
			       kGlRgba, kGlUnsignedByte, nullptr);
		g.glBindFramebuffer(kGlFramebuffer, fboRgb_);
		g.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2D, texRgb_, 0);
		if (g.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete)
			return false;
		rgbAllocW_ = rgbW;
		rgbAllocH_ = rgbH;
	}
	if (outAllocW_ != outW || outAllocH_ != outH) {
		g.glBindTexture(kGlTexture2D, texY_);
		g.glTexImage2D(kGlTexture2D, 0, kGlR8, outW, outH, 0,
			       kGlRed, kGlUnsignedByte, nullptr);
		g.glBindFramebuffer(kGlFramebuffer, fboY_);
		g.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2D, texY_, 0);
		if (g.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete)
			return false;

		g.glBindTexture(kGlTexture2D, texUV_);
		g.glTexImage2D(kGlTexture2D, 0, kGlRg8, outW / 2, outH / 2, 0,
			       kGlRg, kGlUnsignedByte, nullptr);
		g.glBindFramebuffer(kGlFramebuffer, fboUV_);
		g.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2D, texUV_, 0);
		if (g.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete)
			return false;

		outAllocW_ = outW;
		outAllocH_ = outH;
	}
	return true;
}

static int64_t timeDiffNs(const timespec &a, const timespec &b)
{
	return (int64_t(a.tv_sec) - int64_t(b.tv_sec)) * 1000000000LL +
	       (int64_t(a.tv_nsec) - int64_t(b.tv_nsec));
}

bool DebayerGles::process(const uint8_t *rawData, unsigned int rawStride,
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
			 bool *usedZeroCopy)
{
	if (usedZeroCopy)
		*usedZeroCopy = false;
	if (disabled_ || !rawData || (outW & 1) || (outH & 1) ||
	    (srcW & 1) || (srcH & 1) || srcW < 2 || srcH < 2)
		return false;

	{
		static int dbgRawScan = 0;
		if (dbgRawScan++ < 2 && rawData) {
			unsigned int mn = 255, mx = 0;
			unsigned long long sum = 0, cnt = 0;
			const unsigned int bytes = rawStride * inH;
			for (unsigned int i = 0; i < bytes; i += 7) {
				unsigned int v = rawData[i];
				mn = std::min(mn, v);
				mx = std::max(mx, v);
				sum += v;
				cnt++;
			}
			EGL_LOGI("RAWSCAN stride=%u h=%u bytes=%u min=%u max=%u avg=%.1f s0=%u s1=%u s2=%u mid=%u",
				 rawStride, inH, bytes, mn, mx, double(sum) / cnt,
				 rawData[0], rawData[1], rawData[2],
				 rawData[(inH / 2) * rawStride + rawStride / 2]);
		}
	}

	timespec t0 = {}, tUp = {}, tDr = {}, tEnd = {};
	clock_gettime(CLOCK_MONOTONIC_RAW, &t0);

	if (!initGL())
		return false;

	SharedGL &g = sharedGL();
	pthread_t self = pthread_self();
	bool newContext = false;
	if (!hasOwner_) {
		ownerThread_ = self;
		hasOwner_ = true;
	} else if (!pthread_equal(ownerThread_, self)) {
		/* The old context is still current on the previous SWIsp worker
		 * thread; create a shared context for this thread instead of
		 * failing with EGL_BAD_ACCESS. */
		const EGLint ctxAttr[] = { kEglContextClientVersion, 3, kEglNone };
		void *newCtx = g.eglCreateContext(eglDisplay_, g.config, eglContext_, ctxAttr);
		if (newCtx == kEglNoContext) {
			fail("eglCreateContext(worker)", g.eglGetError());
			return false;
		}
		eglContext_ = newCtx;
		ownerThread_ = self;
		newContext = true;
	}
	if (!g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, eglContext_)) {
		EGLint err = g.eglGetError();
		/* Retry once with a fresh shared context if the cached one is still
		 * bound to a different thread. */
		const EGLint ctxAttr[] = { kEglContextClientVersion, 3, kEglNone };
		void *newCtx = g.eglCreateContext(eglDisplay_, g.config, eglContext_, ctxAttr);
		if (newCtx != kEglNoContext) {
			eglContext_ = newCtx;
			ownerThread_ = self;
			newContext = true;
			if (g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, eglContext_)) {
				err = 0;
			} else {
				err = g.eglGetError();
			}
		}
		if (err) {
			fail("eglMakeCurrent(frame)", err);
			return false;
		}
	}
	if (newContext) {
		/* VAOs and FBOs are container objects and are NOT shared between
		 * EGL contexts, even when the contexts share textures/programs.
		 * Recreate them and force FBO attachments to be re-established. */
		createContextObjects();
	}
	if (!ensureTargets(rawStride, inH, srcW, srcH, outW, outH)) {
		fail("ensureTargets", g.glGetError());
		return false;
	}

	g.glPixelStorei(kGlUnpackAlignment, 1);
	g.glPixelStorei(kGlUnpackRowLength, 0);
	g.glActiveTexture(kGlTexture0);
	g.glBindTexture(kGlTexture2D, texRaw_);
	g.glTexSubImage2D(kGlTexture2D, 0, 0, 0, rawStride, inH,
			  kGlRedInteger, kGlUnsignedByte, rawData);

	uint8_t lut[256 * 4];
	for (unsigned int i = 0; i < 256; i++) {
		lut[4 * i + 0] = swapRB ? params.blue[i] : params.red[i];
		lut[4 * i + 1] = params.green[i];
		lut[4 * i + 2] = swapRB ? params.red[i] : params.blue[i];
		lut[4 * i + 3] = params.gammaLut[i];
	}
	g.glActiveTexture(kGlTexture1);
	g.glBindTexture(kGlTexture2D, texLut_);
	g.glTexSubImage2D(kGlTexture2D, 0, 0, 0, 256, 1,
			  kGlRgba, kGlUnsignedByte, lut);

	float ccmMat[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
	if (ccmEnabled) {
		/* The per-channel CCM LUTs are linear: table[i] =
		 * (i - black) * gain * matrixCol.  Collapse them to a 3x3
		 * matrix uniform; avoids 3 RGBA16I texture fetches per pixel
		 * (and per-frame table upload), which dominated 4K GPU time. */
		const auto &cR = swapRB ? params.blueCcm : params.redCcm;
		const auto &cG = params.greenCcm;
		const auto &cB = swapRB ? params.redCcm : params.blueCcm;
		const int black = static_cast<int>(params.lsc.blackLevel);
		/* Rows saturate once sig*gain reaches maxSig, so table[255]
		 * is NOT the linear coefficient. Sample low in the linear
		 * region (sig = 64) where gain<3.7 is guaranteed unsaturated. */
		int i0 = std::min(255, std::max(black + 1, black + 64));
		const int span = std::max(1, i0 - black);
		auto col = [&](const DebayerParams::CcmColumn &c, int colIdx) {
			float r = swapRB ? c.b : c.r;
			float g = c.g;
			float b = swapRB ? c.r : c.b;
			ccmMat[colIdx * 3 + 0] = r / span;
			ccmMat[colIdx * 3 + 1] = g / span;
			ccmMat[colIdx * 3 + 2] = b / span;
		};
		col(cR[i0], 0);
		col(cG[i0], 1);
		col(cB[i0], 2);
	}

	int useLsc = (params.lsc.width > 0 && params.lsc.height > 0) ? 1 : 0;
	if (useLsc) {
		const unsigned int gw = params.lsc.width;
		const unsigned int gh = params.lsc.height;
		/* Use filterable RGBA8 instead of GL_RGB32F: Freedreno's
		 * 32F linear sampling is extremely slow (not filterable in ES3
		 * without OES_texture_float_linear) and dominated 4K debayer.
		 * Gains are in [0, 2], stored as gain/2. */
		std::vector<uint8_t> lsc(gw * gh * 4);
		for (unsigned int i = 0; i < gw * gh; i++) {
			auto enc = [](float v) {
				v = std::clamp(v, 0.0f, 2.0f);
				return static_cast<uint8_t>(std::lround(v * 127.5f));
			};
			lsc[4 * i + 0] = enc(params.lsc.r[i]);
			lsc[4 * i + 1] = enc(params.lsc.g[i]);
			lsc[4 * i + 2] = enc(params.lsc.b[i]);
			lsc[4 * i + 3] = 255;
		}
		g.glActiveTexture(kGlTexture2);
		g.glBindTexture(kGlTexture2D, texLsc_);
		g.glTexImage2D(kGlTexture2D, 0, kGlRgba8, gw, gh, 0,
			       kGlRgba, kGlUnsignedByte, lsc.data());
	}
	clock_gettime(CLOCK_MONOTONIC_RAW, &tUp);

	g.glBindVertexArray(vao_);

	/* Pass 1: RAW10 -> RGB at the source crop resolution */
	g.glBindFramebuffer(kGlFramebuffer, fboRgb_);
	g.glViewport(0, 0, srcW, srcH);
	g.glUseProgram(progRgb_);
	g.glActiveTexture(kGlTexture0);
	g.glBindTexture(kGlTexture2D, texRaw_);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uRaw"), 0);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uLut"), 1);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uLsc"), 2);
	g.glUniformMatrix3fv(g.glGetUniformLocation(progRgb_, "uCcm"), 1, 0, ccmMat);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uInSize"), inW, inH);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uWinOff"), srcX, srcY);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uOutSize"), outW, outH);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uPhase"), bayerPhaseX, bayerPhaseY);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uUseCcm"), ccmEnabled ? 1 : 0);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uUseLsc"), useLsc);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uSwapRB"), swapRB ? 1 : 0);
	g.glUniform1f(g.glGetUniformLocation(progRgb_, "uBlackLevel"), float(params.lsc.blackLevel));
	g.glUniform4f(g.glGetUniformLocation(progRgb_, "uLscMap"),
		      params.lsc.originX, params.lsc.originY,
		      params.lsc.scaleX, params.lsc.scaleY);
	g.glDrawArrays(kGlTriangleStrip, 0, 4);

	{
		static int dbgSh = 0;
		if (dbgSh++ < 4) {
			uint8_t px[4] = { 0, 0, 0, 0 };
			g.glPixelStorei(kGlPackAlignment, 1);
			g.glReadPixels(static_cast<GLint>(srcW / 2), static_cast<GLint>(srcH / 2),
				       1, 1, kGlRgba, kGlUnsignedByte, px);
			EGL_LOGI("DBGSH px=%d,%d,%d,%d lsc=%ux%u map=%f,%f,%f,%f bl=%u in=%ux%u src=%ux%u+%u+%u out=%ux%u raw=%p",
				 px[0], px[1], px[2], px[3],
				 params.lsc.width, params.lsc.height,
				 params.lsc.originX, params.lsc.originY,
				 params.lsc.scaleX, params.lsc.scaleY,
				 params.lsc.blackLevel,
				 inW, inH, srcW, srcH, srcX, srcY, outW, outH,
				 (const void *)rawData);
		}
	}

	struct DmaBufSync { uint64_t flags; };
	static constexpr unsigned long kDmaBufIoctlSync = 0x40086200UL; /* _IOW('b', 0, struct dma_buf_sync) */
	static constexpr uint64_t kDmaBufSyncWrite = (1ULL << 1);
	static constexpr uint64_t kDmaBufSyncStart = (0ULL << 2);
	static constexpr uint64_t kDmaBufSyncEnd = (1ULL << 2);

	/* Freedreno Mesa 24.3 requires 4096-byte page-aligned plane offsets.
	 * Decouple Y and UV so Y (always offset 0) runs zero-copy on every resolution! */
	{
		static int dbgZc = 0;
		if (dbgZc++ < 3)
			EGL_LOGI("ZCOFF offY=%u fdY=%d offUV=%u fdUV=%d stride=%u dmabufOk=%d",
				 outOffY, outFdY, outOffUV, outFdUV, outStride, dmabufOutOk_ ? 1 : 0);
	}
	EGLImageKHR imgY = kEglNoImage;
	EGLImageKHR imgUV = kEglNoImage;
	bool zcY = false;
	bool zcUV = false;

	if (dmabufOutOk_ && outFdY >= 0 && (outOffY % 4096 == 0)) {
		const EGLint attrY[] = {
			kEglWidth, static_cast<EGLint>(outW),
			kEglHeight, static_cast<EGLint>(outH),
			kEglLinuxDrmFourccExt, kDrmFormatR8,
			kEglDmaBufPlane0FdExt, outFdY,
			kEglDmaBufPlane0OffsetExt, static_cast<EGLint>(outOffY),
			kEglDmaBufPlane0PitchExt, static_cast<EGLint>(outStride),
			kEglNone,
		};
		imgY = g.eglCreateImageKHR(eglDisplay_, kEglNoContext, kEglLinuxDmaBufExt, nullptr, attrY);
		if (imgY != kEglNoImage) {
			g.glActiveTexture(kGlTexture0);
			g.glBindTexture(kGlTexture2D, texDmabufY_);
			g.glEGLImageTargetTexture2DOES(kGlTexture2D, imgY);
			g.glBindFramebuffer(kGlFramebuffer, fboDmabufY_);
			g.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2D, texDmabufY_, 0);
			if (g.glCheckFramebufferStatus(kGlFramebuffer) == kGlFramebufferComplete) {
				zcY = true;
			} else {
				g.eglDestroyImageKHR(eglDisplay_, imgY);
				imgY = kEglNoImage;
			}
		} else {
			static bool loggedImgYFail = false;
			if (!loggedImgYFail) {
				loggedImgYFail = true;
				EGL_LOGE("Zero-copy Y eglCreateImageKHR failed (err=0x%x) %ux%u offY=%u pitch=%u",
					 g.eglGetError(), outW, outH, outOffY, outStride);
			}
		}
	}

	if (dmabufOutOk_ && outFdUV >= 0 && (outOffUV % 4096 == 0)) {
		const EGLint attrUV[] = {
			kEglWidth, static_cast<EGLint>(outW / 2),
			kEglHeight, static_cast<EGLint>(outH / 2),
			kEglLinuxDrmFourccExt, kDrmFormatGR88,
			kEglDmaBufPlane0FdExt, outFdUV,
			kEglDmaBufPlane0OffsetExt, static_cast<EGLint>(outOffUV),
			kEglDmaBufPlane0PitchExt, static_cast<EGLint>(outStride),
			kEglNone,
		};
		imgUV = g.eglCreateImageKHR(eglDisplay_, kEglNoContext, kEglLinuxDmaBufExt, nullptr, attrUV);
		if (imgUV != kEglNoImage) {
			g.glActiveTexture(kGlTexture0);
			g.glBindTexture(kGlTexture2D, texDmabufUV_);
			g.glEGLImageTargetTexture2DOES(kGlTexture2D, imgUV);
			g.glBindFramebuffer(kGlFramebuffer, fboDmabufUV_);
			g.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2D, texDmabufUV_, 0);
			if (g.glCheckFramebufferStatus(kGlFramebuffer) == kGlFramebufferComplete) {
				zcUV = true;
			} else {
				g.eglDestroyImageKHR(eglDisplay_, imgUV);
				imgUV = kEglNoImage;
			}
		} else {
			static bool loggedImgUVFail = false;
			if (!loggedImgUVFail) {
				loggedImgUVFail = true;
				EGL_LOGE("Zero-copy UV eglCreateImageKHR failed (err=0x%x) %ux%u offUV=%u pitch=%u",
					 g.eglGetError(), outW, outH, outOffUV, outStride);
			}
		}
	}

	if ((!zcY && !yuvY) || (!zcUV && !yuvUV)) {
		if (imgY != kEglNoImage) g.eglDestroyImageKHR(eglDisplay_, imgY);
		if (imgUV != kEglNoImage) g.eglDestroyImageKHR(eglDisplay_, imgUV);
		return false;
	}

	/* Pass 2: Y plane */
	g.glBindFramebuffer(kGlFramebuffer, zcY ? fboDmabufY_ : fboY_);
	g.glViewport(0, 0, outW, outH);
	g.glUseProgram(progY_);
	g.glActiveTexture(kGlTexture0);
	g.glBindTexture(kGlTexture2D, texRgb_);
	g.glUniform1i(g.glGetUniformLocation(progY_, "uRgb"), 0);
	g.glUniform2i(g.glGetUniformLocation(progY_, "uOutSize"), outW, outH);
	g.glDrawArrays(kGlTriangleStrip, 0, 4);

	/* Pass 3: UV plane */
	g.glBindFramebuffer(kGlFramebuffer, zcUV ? fboDmabufUV_ : fboUV_);
	g.glViewport(0, 0, outW / 2, outH / 2);
	g.glUseProgram(progUV_);
	g.glUniform1i(g.glGetUniformLocation(progUV_, "uRgb"), 0);
	g.glUniform2i(g.glGetUniformLocation(progUV_, "uOutSize"), outW, outH);
	g.glUniform1i(g.glGetUniformLocation(progUV_, "uSwapCbCr"), swapCbCr ? 1 : 0);
	g.glDrawArrays(kGlTriangleStrip, 0, 4);
	clock_gettime(CLOCK_MONOTONIC_RAW, &tDr);

	/* Read back only plane(s) that did not use zero-copy */
	if (!zcY || !zcUV) {
		DmaBufSync syncStart{ kDmaBufSyncStart | kDmaBufSyncWrite };
		DmaBufSync syncEnd{ kDmaBufSyncEnd | kDmaBufSyncWrite };
		const bool syncY = !zcY && outFdY >= 0;
		const bool syncUV = !zcUV && outFdUV >= 0 && (!syncY || outFdUV != outFdY);
		if (syncY)
			ioctl(outFdY, kDmaBufIoctlSync, &syncStart);
		if (syncUV)
			ioctl(outFdUV, kDmaBufIoctlSync, &syncStart);

		g.glPixelStorei(kGlPackAlignment, 1);
		if (!zcY) {
			g.glBindFramebuffer(kGlFramebuffer, fboY_);
			g.glPixelStorei(kGlPackRowLength, outStride);
			g.glReadPixels(0, 0, outW, outH, kGlRed, kGlUnsignedByte, yuvY);
		}
		if (!zcUV) {
			g.glBindFramebuffer(kGlFramebuffer, fboUV_);
			g.glPixelStorei(kGlPackRowLength, outStride / 2);
			g.glReadPixels(0, 0, outW / 2, outH / 2, kGlRg, kGlUnsignedByte, yuvUV);
		}
		g.glPixelStorei(kGlPackRowLength, 0);

		if (syncY)
			ioctl(outFdY, kDmaBufIoctlSync, &syncEnd);
		if (syncUV)
			ioctl(outFdUV, kDmaBufIoctlSync, &syncEnd);
	}

	if (zcY || zcUV) {
		g.glFinish();
		if (imgY != kEglNoImage) g.eglDestroyImageKHR(eglDisplay_, imgY);
		if (imgUV != kEglNoImage) g.eglDestroyImageKHR(eglDisplay_, imgUV);
	}
	clock_gettime(CLOCK_MONOTONIC_RAW, &tEnd);

	GLenum err = g.glGetError();
	if (err != 0) {
		fail("glGetError after frame", err);
		return false;
	}

	const int zcMode = (zcY ? 1 : 0) + (zcUV ? 1 : 0);
	if (usedZeroCopy)
		*usedZeroCopy = (zcMode == 2);

	static int64_t upSum = 0, drSum = 0, finSum = 0;
	upSum += timeDiffNs(tUp, t0);
	drSum += timeDiffNs(tDr, tUp);
	finSum += timeDiffNs(tEnd, tDr);
	perfTimeNs_ += timeDiffNs(tEnd, t0);
	if (++perfCount_ == 60) {
		const int64_t avgUs = perfTimeNs_ / (1000LL * perfCount_);
		const double fps = avgUs > 0 ? 1e6 / avgUs : 0.0;
		EGL_LOGI("Adreno530-EGL %ux%u zc=%d: avg %lld us/f (max %.1f fps) [up=%lld draw=%lld %s=%lld]",
			 outW, outH, zcMode, (long long)avgUs, fps,
			 (long long)(upSum / 60000LL),
			 (long long)(drSum / 60000LL),
			 (zcMode == 2) ? "finish" : (zcMode == 1 ? "uvread" : "read"),
			 (long long)(finSum / 60000LL));
		perfCount_ = 0;
		perfTimeNs_ = upSum = drSum = finSum = 0;
	}
	return true;
}

} /* namespace libcamera */
