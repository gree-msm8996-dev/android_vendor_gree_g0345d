/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Lens shading correction (grid based)
 *
 * Parses a per-channel gain grid from the camera tuning file and hands it to
 * the software ISP through DebayerParams. The debayer subtracts the black
 * level, multiplies each raw sample by the bilinearly interpolated gain of its
 * colour channel and re-adds the black level, before statistics and colour
 * processing. The gain grid is produced offline by tools/lsc_calib.py from a
 * flat-field frame.
 */

#include "lsc.h"

#include <libcamera/base/log.h>

namespace libcamera {

LOG_DEFINE_CATEGORY(IPASoftLsc)

namespace ipa::softisp::algorithms {

int Lsc::init(IPAContext &context, const ValueNode &tuningData)
{
	const auto grid = tuningData["grid"].get<std::vector<uint32_t>>();
	if (!grid || grid->size() != 2) {
		LOG(IPASoftLsc, Error)
			<< "LSC 'grid' must be [width, height]";
		return -EINVAL;
	}

	const uint32_t width = (*grid)[0];
	const uint32_t height = (*grid)[1];

	if (width < 2 || height < 2 ||
	    width > DebayerParams::kLscMaxWidth ||
	    height > DebayerParams::kLscMaxHeight) {
		LOG(IPASoftLsc, Error)
			<< "LSC grid size " << width << "x" << height
			<< " out of range 2x2 - " << DebayerParams::kLscMaxWidth
			<< "x" << DebayerParams::kLscMaxHeight;
		return -EINVAL;
	}

	const auto r = tuningData["r"].get<std::vector<float>>();
	const auto g = tuningData["g"].get<std::vector<float>>();
	const auto b = tuningData["b"].get<std::vector<float>>();
	const size_t nodes = static_cast<size_t>(width) * height;

	if (!r || !g || !b || r->size() != nodes || g->size() != nodes ||
	    b->size() != nodes) {
		LOG(IPASoftLsc, Error)
			<< "LSC 'r'/'g'/'b' must each contain " << nodes
			<< " values (" << width << "x" << height << ")";
		return -EINVAL;
	}

	grid_ = {};
	grid_.width = width;
	grid_.height = height;
	for (size_t i = 0; i < nodes; i++) {
		grid_.r[i] = (*r)[i];
		grid_.g[i] = (*g)[i];
		grid_.b[i] = (*b)[i];
	}
	valid_ = true;
	context.lscEnabled = true;

	LOG(IPASoftLsc, Info)
		<< "Lens shading correction grid " << width << "x" << height;

	return 0;
}

void Lsc::prepare(IPAContext &context,
		  [[maybe_unused]] const uint32_t frame,
		  [[maybe_unused]] IPAFrameContext &frameContext,
		  DebayerParams *params)
{
	if (!valid_)
		return;

	/*
	 * The black level may be refined at runtime by the BlackLevel
	 * algorithm, so pick it up here rather than at init time. The debayer
	 * subtracts it before applying the gain and re-adds it afterwards.
	 */
	DebayerParams::LscGrid grid = grid_;
	grid.blackLevel = context.activeState.blc.level;
	params->lsc = grid;
}

REGISTER_IPA_ALGORITHM(Lsc, "Lsc")

} /* namespace ipa::softisp::algorithms */

} /* namespace libcamera */
