/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Adreno 530 / GLES 3.0 GPU shader soft ISP backend (runtime dlopen).
 * - Process-wide singleton EGLDisplay (safe across Cam 0 <-> Cam 1 switches).
 * - Bit-exact 256x3 RGBA16I CCM lookup tables + 256x1 RGBA8 LUT.
 * - Zero-copy dmabuf FBO output via EGL_EXT_image_dma_buf_import + fallback.
 */

#include "debayer_egl.h"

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
#define EGL_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "DebayerEGL", __VA_ARGS__)
#define EGL_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "DebayerEGL", __VA_ARGS__)
#else
#include <cstdio>
#define EGL_LOGI(...) do { fprintf(stderr, "[DebayerEGL] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#define EGL_LOGE(...) do { fprintf(stderr, "[DebayerEGL ERR] " __VA_ARGS__); fputc('\n', stderr); } while (0)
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

	g.eglLib = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
	if (!g.eglLib)
		g.eglLib = dlopen("/vendor/lib64/egl/libEGL_mesa.so", RTLD_NOW | RTLD_LOCAL);
	g.glesLib = dlopen("libGLESv2.so", RTLD_NOW | RTLD_LOCAL);
	if (!g.glesLib)
		g.glesLib = dlopen("/vendor/lib64/egl/libGLESv2_mesa.so", RTLD_NOW | RTLD_LOCAL);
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
uniform isampler2D uCcmLut;
uniform sampler2D uLsc;
uniform ivec2 uInSize;
uniform ivec2 uWinOff;
uniform ivec2 uOutSize;
uniform ivec2 uPhase;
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
    float ul = rawAt(p + ivec2(-1, -1));
    float ur = rawAt(p + ivec2( 1, -1));
    float dl = rawAt(p + ivec2(-1,  1));
    float dr = rawAt(p + ivec2( 1,  1));

    vec3 rgb;
    if (ch == 0) {
        rgb = vec3(c, 0.25 * (l + r + u + d), 0.25 * (ul + ur + dl + dr));
    } else if (ch == 2) {
        rgb = vec3(0.25 * (ul + ur + dl + dr), 0.25 * (l + r + u + d), c);
    } else {
        int ry = (p.y + uPhase.y) & 1;
        if (ry == 0)
            rgb = vec3(0.5 * (l + r), c, 0.5 * (u + d));
        else
            rgb = vec3(0.5 * (u + d), c, 0.5 * (l + r));
    }

    if (uUseLsc != 0) {
        vec2 luv = (vec2(p) + 0.5) / vec2(uInSize);
        vec3 g = texture(uLsc, luv).rgb;
        vec3 v = max(rgb - vec3(uBlackLevel), vec3(0.0));
        rgb = clamp(v * g + vec3(uBlackLevel), 0.0, 255.0);
    }

    if (uSwapRB != 0)
        rgb = rgb.bgr;

    ivec3 ri = clamp(ivec3(rgb + 0.5), ivec3(0), ivec3(255));

    if (uUseCcm != 0) {
        ivec3 c0 = texelFetch(uCcmLut, ivec2(ri.r, 0), 0).rgb;
        ivec3 c1 = texelFetch(uCcmLut, ivec2(ri.g, 1), 0).rgb;
        ivec3 c2 = texelFetch(uCcmLut, ivec2(ri.b, 2), 0).rgb;
        ivec3 idx = clamp(c0 + c1 + c2, ivec3(0), ivec3(255));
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
float lumaAt(ivec2 p) {
    p = clamp(p, ivec2(0), uOutSize - ivec2(1));
    vec2 uv = (vec2(p) + 0.5) / vec2(uOutSize);
    vec3 c = texture(uRgb, uv).rgb * 255.0;
    return (77.0 * c.r + 150.0 * c.g + 29.0 * c.b + 128.0) / 65280.0;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float yc = lumaAt(p);
    float blur = 0.25 * (lumaAt(p + ivec2(-1, 0)) + lumaAt(p + ivec2(1, 0)) +
                         lumaAt(p + ivec2(0, -1)) + lumaAt(p + ivec2(0, 1)));
    float diff = yc - blur;
    float ad = abs(diff);
    /* Coring: suppress micro-noise below 3/255, sharpen real edges smoothly */
    float sharp = (ad > 0.012) ? sign(diff) * (ad - 0.012) * 0.28 : 0.0;
    fragY = clamp(yc + sharp, 0.0, 1.0);
}
)";

static const char *kFsUV = R"(#version 300 es
precision highp float;
uniform sampler2D uRgb;
uniform ivec2 uOutSize;
uniform int uSwapCbCr;
out vec2 fragUV;
vec3 rgbAt(ivec2 p) {
    p = clamp(p, ivec2(0), uOutSize - ivec2(1));
    vec2 uv = (vec2(p) + 0.5) / vec2(uOutSize);
    return texture(uRgb, uv).rgb;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) * 2;
    vec3 c0 = rgbAt(p);
    vec3 c1 = rgbAt(p + ivec2(1, 0));
    vec3 c2 = rgbAt(p + ivec2(0, 1));
    vec3 c3 = rgbAt(p + ivec2(1, 1));
    vec3 c = (c0 + c1 + c2 + c3) * 0.25 * 255.0;
    float u = ((-43.0 * c.r - 85.0 * c.g + 128.0 * c.b + 128.0) / 256.0 + 128.0) / 255.0;
    float v = ((128.0 * c.r - 107.0 * c.g - 21.0 * c.b + 128.0) / 256.0 + 128.0) / 255.0;
    vec2 uv = clamp(vec2(u, v), 0.0, 1.0);
    fragUV = (uSwapCbCr != 0) ? vec2(uv.y, uv.x) : uv;
}
)";

DebayerEGL::DebayerEGL()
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

DebayerEGL::~DebayerEGL()
{
	cleanupGL();
}

void DebayerEGL::fail(const char *stage, int err)
{
	EGL_LOGE("GPU soft ISP disabled at %s (err=0x%x); falling back to DebayerCpu", stage, err);
	disabled_ = true;
	cleanupGL();
}

void DebayerEGL::cleanupGL()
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
	rawAllocW_ = rawAllocH_ = rgbAllocW_ = rgbAllocH_ = outAllocW_ = outAllocH_ = 0;
	initialized_ = false;
}

unsigned int DebayerEGL::compileShader(unsigned int type, const char *src)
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

unsigned int DebayerEGL::linkProgram(const char *vsSrc, const char *fsSrc)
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

bool DebayerEGL::initGL()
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

	g.glGenVertexArrays(1, &vao_);
	g.glBindVertexArray(vao_);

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

	GLuint fbos[5] = {};
	g.glGenFramebuffers(5, fbos);
	fboRgb_ = fbos[0]; fboY_ = fbos[1]; fboUV_ = fbos[2];
	fboDmabufY_ = fbos[3]; fboDmabufUV_ = fbos[4];

	dmabufOutOk_ = (g.eglCreateImageKHR && g.eglDestroyImageKHR && g.glEGLImageTargetTexture2DOES);
	initialized_ = true;
	return true;
}

bool DebayerEGL::ensureTargets(unsigned int inStride, unsigned int inH,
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

bool DebayerEGL::process(const uint8_t *rawData, unsigned int rawStride,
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

	timespec t0 = {}, tUp = {}, tDr = {}, tEnd = {};
	clock_gettime(CLOCK_MONOTONIC_RAW, &t0);

	if (!initGL())
		return false;

	SharedGL &g = sharedGL();
	if (!g.eglMakeCurrent(eglDisplay_, kEglNoSurface, kEglNoSurface, eglContext_)) {
		fail("eglMakeCurrent(frame)", g.eglGetError());
		return false;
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

	if (ccmEnabled) {
		int16_t ccmTbl[3 * 256 * 4];
		const auto &cR = swapRB ? params.blueCcm : params.redCcm;
		const auto &cG = params.greenCcm;
		const auto &cB = swapRB ? params.redCcm : params.blueCcm;
		for (unsigned int i = 0; i < 256; i++) {
			ccmTbl[(0 * 256 + i) * 4 + 0] = swapRB ? cR[i].b : cR[i].r;
			ccmTbl[(0 * 256 + i) * 4 + 1] = cR[i].g;
			ccmTbl[(0 * 256 + i) * 4 + 2] = swapRB ? cR[i].r : cR[i].b;
			ccmTbl[(0 * 256 + i) * 4 + 3] = 0;
			ccmTbl[(1 * 256 + i) * 4 + 0] = swapRB ? cG[i].b : cG[i].r;
			ccmTbl[(1 * 256 + i) * 4 + 1] = cG[i].g;
			ccmTbl[(1 * 256 + i) * 4 + 2] = swapRB ? cG[i].r : cG[i].b;
			ccmTbl[(1 * 256 + i) * 4 + 3] = 0;
			ccmTbl[(2 * 256 + i) * 4 + 0] = swapRB ? cB[i].b : cB[i].r;
			ccmTbl[(2 * 256 + i) * 4 + 1] = cB[i].g;
			ccmTbl[(2 * 256 + i) * 4 + 2] = swapRB ? cB[i].r : cB[i].b;
			ccmTbl[(2 * 256 + i) * 4 + 3] = 0;
		}
		g.glActiveTexture(kGlTexture3);
		g.glBindTexture(kGlTexture2D, texCcm_);
		g.glTexSubImage2D(kGlTexture2D, 0, 0, 0, 256, 3,
				  kGlRgbaInteger, kGlShort, ccmTbl);
	}

	int useLsc = (params.lsc.width > 0 && params.lsc.height > 0) ? 1 : 0;
	if (useLsc) {
		const unsigned int gw = params.lsc.width;
		const unsigned int gh = params.lsc.height;
		std::vector<float> lsc(gw * gh * 3);
		for (unsigned int i = 0; i < gw * gh; i++) {
			lsc[3 * i + 0] = params.lsc.r[i];
			lsc[3 * i + 1] = params.lsc.g[i];
			lsc[3 * i + 2] = params.lsc.b[i];
		}
		g.glActiveTexture(kGlTexture2);
		g.glBindTexture(kGlTexture2D, texLsc_);
		g.glTexImage2D(kGlTexture2D, 0, kGlRgb32F, gw, gh, 0,
			       kGlRgb, kGlFloat, lsc.data());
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
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uCcmLut"), 3);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uInSize"), inW, inH);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uWinOff"), srcX, srcY);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uOutSize"), outW, outH);
	g.glUniform2i(g.glGetUniformLocation(progRgb_, "uPhase"), bayerPhaseX, bayerPhaseY);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uUseCcm"), ccmEnabled ? 1 : 0);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uUseLsc"), useLsc);
	g.glUniform1i(g.glGetUniformLocation(progRgb_, "uSwapRB"), swapRB ? 1 : 0);
	g.glUniform1f(g.glGetUniformLocation(progRgb_, "uBlackLevel"), float(params.lsc.blackLevel));
	g.glDrawArrays(kGlTriangleStrip, 0, 4);

	struct DmaBufSync { uint64_t flags; };
	static constexpr unsigned long kDmaBufIoctlSync = 0x40086200UL; /* _IOW('b', 0, struct dma_buf_sync) */
	static constexpr uint64_t kDmaBufSyncWrite = (1ULL << 1);
	static constexpr uint64_t kDmaBufSyncStart = (0ULL << 2);
	static constexpr uint64_t kDmaBufSyncEnd = (1ULL << 2);

	/* Freedreno Mesa 24.3 requires 4096-byte page-aligned plane offsets.
	 * Decouple Y and UV so Y (always offset 0) runs zero-copy on every resolution! */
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
