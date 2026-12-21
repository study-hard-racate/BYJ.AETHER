#include "app/OperationGuide.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        const QString html = aether::app::operationGuideHtml();
        const std::vector<std::string> requiredSections{
            "AETHER 操作指南", "解锁与画面状态", "双手如何分工", "握拳聚集",
            "原地爆炸", "挥动发射", "冻结", "环绕视角", "局部抓取",
            "个人手势校准", "本次运行保存截图", "摄像头、异常与退出", "键盘快捷键",
            "推荐首次体验顺序", "恢复默认", "F11", "握拳约 180 ms",
        };
        for (const std::string& section : requiredSections) {
            require(html.contains(QString::fromStdString(section)),
                    "operation guide is missing section or instruction: " + section);
        }
        require(html.contains(QStringLiteral("不上传")) &&
                    html.contains(QStringLiteral("重新做中性解锁")),
                "privacy or reconnect behavior is missing from operation guide");
        require(!html.contains(QStringLiteral("G / X / F / V")),
                "operation guide advertises keyboard simulation that is not implemented");
        std::cout << "Operation guide tests passed: all feature groups, shortcuts, privacy, "
                     "calibration and reconnect instructions are present.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Operation guide test failed: " << exception.what() << '\n';
        return 1;
    }
}
