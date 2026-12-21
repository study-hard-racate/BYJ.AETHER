#pragma once

#include <QString>

namespace aether::app {

// Complete, user-facing instructions for the features currently wired into
// the desktop application. Kept separate from the dialog so content can be
// reviewed and regression-tested without constructing widgets.
QString operationGuideHtml();

}  // namespace aether::app
