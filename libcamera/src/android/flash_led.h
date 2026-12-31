/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Android camera HAL flash & torch helper backed by the Linux LED class flash node.
 *
 * Exposes torch ("brightness") and single-shot strobe ("flash_brightness",
 * "flash_timeout", "flash_strobe") over /sys/class/leds/white:flash.
 */

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>

class FlashLed
{
public:
	/* Fallback node when the HAL configuration does not name one. */
	static constexpr const char *defaultPath = "/sys/class/leds/white:flash";

	FlashLed() = default;

	explicit FlashLed(const std::string &path)
		: path_(path)
	{
		refresh();
	}

	bool available() const
	{
		return !path_.empty() && maxBrightness_ > 0;
	}

	bool flashSupported() const
	{
		return available() && maxFlashBrightness_ > 0 &&
		       ::access((path_ + "/flash_strobe").c_str(), F_OK) == 0;
	}

	unsigned int maxBrightness() const { return maxBrightness_; }
	unsigned int maxFlashBrightness() const { return maxFlashBrightness_; }
	unsigned int maxFlashTimeout() const { return maxFlashTimeout_; }

	int torchBrightness() const
	{
		return maxBrightness_ > 0 ? maxBrightness_ / 2 : 0;
	}

	/* Enable or disable torch mode. Returns 0 or a negative errno. */
	int setTorch(bool enable) const
	{
		if (path_.empty())
			return -ENODEV;

		std::string value = enable ? std::to_string(torchBrightness()) : "0";
		return writeAttr("brightness", value);
	}

	/* Fire or stop high-current flash strobe. Returns 0 or a negative errno. */
	int setFlashStrobe(bool enable,
			   unsigned int brightnessUa = 625000,
			   unsigned int timeoutUs = 1280000) const
	{
		if (path_.empty())
			return -ENODEV;

		if (!enable)
			return writeAttr("flash_strobe", "0");

		/* Ensure torch mode is off before strobing. */
		writeAttr("brightness", "0");

		if (maxFlashTimeout_ > 0) {
			unsigned int t = std::min(timeoutUs, maxFlashTimeout_);
			writeAttr("flash_timeout", std::to_string(t));
		}
		if (maxFlashBrightness_ > 0) {
			unsigned int b = std::min(brightnessUa, maxFlashBrightness_);
			writeAttr("flash_brightness", std::to_string(b));
		}
		return writeAttr("flash_strobe", "1");
	}

	/* Safely disable both strobe and torch. */
	void turnOff() const
	{
		if (path_.empty())
			return;
		writeAttr("flash_strobe", "0");
		writeAttr("brightness", "0");
	}

private:
	int writeAttr(const char *attr, const std::string &value) const
	{
		std::string file = path_ + "/" + attr;
		int fd = ::open(file.c_str(), O_WRONLY | O_CLOEXEC);
		if (fd < 0)
			return -errno;

		ssize_t ret = ::write(fd, value.c_str(), value.size());
		int err = ret < 0 ? -errno : 0;

		::close(fd);
		return err;
	}

	unsigned int readUintAttr(const char *attr) const
	{
		std::string file = path_ + "/" + attr;
		FILE *fh = std::fopen(file.c_str(), "r");
		if (!fh)
			return 0;

		unsigned int value = 0;
		int ret = std::fscanf(fh, "%u", &value);
		std::fclose(fh);
		return ret == 1 ? value : 0;
	}

	void refresh()
	{
		maxBrightness_ = 0;
		maxFlashBrightness_ = 0;
		maxFlashTimeout_ = 0;
		if (path_.empty())
			return;

		unsigned int value = readUintAttr("max_brightness");
		if (value > 0 && ::access((path_ + "/brightness").c_str(), F_OK) == 0)
			maxBrightness_ = value;

		maxFlashBrightness_ = readUintAttr("max_flash_brightness");
		maxFlashTimeout_ = readUintAttr("max_flash_timeout");
	}

	std::string path_;
	unsigned int maxBrightness_ = 0;
	unsigned int maxFlashBrightness_ = 0;
	unsigned int maxFlashTimeout_ = 0;
};
