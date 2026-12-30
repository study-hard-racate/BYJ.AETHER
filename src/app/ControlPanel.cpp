#include "app/ControlPanel.h"

#include "particles/VisualPresets.h"

#include <QCheckBox>
#include <QComboBox>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QSlider>
#include <QStyle>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace aether::app {
namespace {

}  // namespace

ControlPanel::ControlPanel(QWidget* parent) : QWidget(parent) {
    setObjectName(QStringLiteral("controlPanel"));
    setAttribute(Qt::WA_StyledBackground, true);
    setMinimumWidth(332);
    setMaximumWidth(372);
    setStyleSheet(QStringLiteral(R"(
        QWidget#controlPanel { background: #09111f; color: #e6f0ff; }
        QLabel { color: #dce8f8; }
        QLabel#eyebrow { color: #58dbe2; font-size: 11px; font-weight: 700; letter-spacing: 2px; }
        QLabel#panelTitle { color: #f4f8ff; font-size: 24px; font-weight: 700; }
        QLabel#panelSubtitle { color: #8093ad; font-size: 12px; }
        QFrame#panelCard { background: #0f1a2d; border: 1px solid #1d304b; border-radius: 16px; }
        QLabel#sectionTitle { color: #f1f6ff; font-size: 15px; font-weight: 700; }
        QLabel#sectionHint { color: #7086a3; font-size: 11px; }
        QLabel#sliderTitle { color: #bfd0e6; font-size: 12px; }
        QLabel#valueLabel { color: #62e0e5; font-size: 12px; font-weight: 700; }
        QLabel#captureTitle { color: #e4eefc; font-size: 12px; font-weight: 600; }
        QLabel#captureSubtitle { color: #6f85a2; font-size: 10px; }
        QLabel#countLabel { color: #8ea5c2; font-size: 11px; }
        QLabel#calibrationHint { color: #8fa6c3; font-size: 11px; }
        QLabel#calibrationSummary { color: #9cb1cb; font-size: 11px; line-height: 1.4; }
        QLabel#footerHint { color: #627895; font-size: 10px; }
        QLabel#deviceStatus { color: #8fa6c3; font-size: 11px; }
        QLabel#deviceStatus[state="ready"] { color: #72e4c2; }
        QLabel#deviceStatus[state="waiting"], QLabel#deviceStatus[state="disconnected"], QLabel#deviceStatus[state="warming"] { color: #f2c56d; }
        QLabel#screenshotStatus { color: #8fa6c3; font-size: 11px; }
        QLabel#screenshotStatus[enabled="true"] { color: #f2c56d; font-weight: 700; }
        QLabel#calibrationBadge { color: #90a6c1; background: #182740; border-radius: 9px; padding: 2px 8px; font-size: 10px; }
        QLabel#calibrationBadge[personal="true"] { color: #062026; background: #59dce1; font-weight: 700; }
        QCheckBox { color: #bfd0e6; font-size: 12px; spacing: 8px; }
        QCheckBox::indicator { width: 32px; height: 17px; border-radius: 8px; background: #263850; }
        QCheckBox::indicator:checked { background: #42ced6; }
        QCheckBox::indicator:hover { border: 1px solid #6ae5e9; }
        QSlider { min-height: 18px; }
        QSlider::groove:horizontal { height: 4px; background: #22344e; border-radius: 2px; }
        QSlider::sub-page:horizontal { background: #4bd4db; border-radius: 2px; }
        QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #dcfbff; border: 2px solid #47cfd7; }
        QSlider::handle:horizontal:hover { background: #ffffff; border-color: #7beef1; }
        QProgressBar { background: #1a2a42; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
        QProgressBar::chunk { background: #53d7dc; border-radius: 3px; }
        QPushButton { border: none; border-radius: 9px; padding: 6px 10px; font-size: 11px; font-weight: 600; }
        QPushButton#captureButton { color: #cce4f4; background: #1b304b; min-width: 70px; }
        QPushButton#captureButton:hover { background: #254766; color: white; }
        QPushButton#captureButton[active="true"] { background: #1e5964; color: #d9fcff; }
        QPushButton#primaryButton { color: #052126; background: #5bdfe3; padding: 8px 12px; }
        QPushButton#primaryButton:hover { background: #78f0f2; }
        QPushButton#secondaryButton { color: #aebfd4; background: #1a2a42; padding: 8px 12px; }
        QPushButton#secondaryButton:hover { color: white; background: #263d5c; }
        QPushButton#guideButton { color: #d9fcff; background: #1d5362; padding: 9px 12px; }
        QPushButton#guideButton:hover { color: white; background: #287084; }
        QPushButton:disabled { color: #526983; background: #152136; }
    )"));

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(16, 16, 16, 18);
    root->setSpacing(12);

    auto* eyebrow = new QLabel(QStringLiteral("AETHER  /  LIVE TUNING"), this);
    eyebrow->setObjectName(QStringLiteral("eyebrow"));
    root->addWidget(eyebrow);
    auto* title = new QLabel(QStringLiteral("体验调校"), this);
    title->setObjectName(QStringLiteral("panelTitle"));
    root->addWidget(title);
    auto* subtitle = new QLabel(QStringLiteral("粒子会按人体深度绕到身后，参数会即时生效并自动保存。"), this);
    subtitle->setObjectName(QStringLiteral("panelSubtitle"));
    subtitle->setWordWrap(true);
    root->addWidget(subtitle);

    auto* reliabilityCard = new QFrame(this);
    reliabilityCard->setObjectName(QStringLiteral("panelCard"));
    auto* reliabilityLayout = new QVBoxLayout(reliabilityCard);
    reliabilityLayout->setContentsMargins(14, 13, 14, 14);
    reliabilityLayout->setSpacing(8);
    auto* reliabilityTitle = new QLabel(QStringLiteral("现场演示与设备"), reliabilityCard);
    reliabilityTitle->setObjectName(QStringLiteral("sectionTitle"));
    reliabilityLayout->addWidget(reliabilityTitle);
    auto* reliabilityHint = new QLabel(
        QStringLiteral("截图只对本次运行生效；每次启动都从关闭状态开始。"), reliabilityCard);
    reliabilityHint->setObjectName(QStringLiteral("sectionHint"));
    reliabilityHint->setWordWrap(true);
    reliabilityLayout->addWidget(reliabilityHint);

    screenshotCheck_ = new QCheckBox(QStringLiteral("本次运行保存截图"), reliabilityCard);
    screenshotCheck_->setChecked(false);
    screenshotCheck_->setToolTip(
        QStringLiteral("开启后每秒保存 latest_ui.jpg，正常退出时保存 best_ui.jpg；关闭会取消待写截图并等待已开始的写入结束。"));
    reliabilityLayout->addWidget(screenshotCheck_);
    screenshotStatus_ = new QLabel(
        QStringLiteral("本次运行截图保存：关闭（默认）"), reliabilityCard);
    screenshotStatus_->setObjectName(QStringLiteral("screenshotStatus"));
    screenshotStatus_->setProperty("enabled", false);
    screenshotStatus_->setWordWrap(true);
    reliabilityLayout->addWidget(screenshotStatus_);

    cameraStatus_ = new QLabel(QStringLiteral("摄像头状态：正在初始化…"), reliabilityCard);
    cameraStatus_->setObjectName(QStringLiteral("deviceStatus"));
    cameraStatus_->setProperty("state", QStringLiteral("starting"));
    cameraStatus_->setWordWrap(true);
    reliabilityLayout->addWidget(cameraStatus_);
    retryCameraButton_ = new QPushButton(QStringLiteral("重试摄像头"), reliabilityCard);
    retryCameraButton_->setObjectName(QStringLiteral("secondaryButton"));
    retryCameraButton_->setEnabled(false);
    reliabilityLayout->addWidget(retryCameraButton_);
    operationGuideButton_ = new QPushButton(
        QStringLiteral("操作指南 · 查看全部功能"), reliabilityCard);
    operationGuideButton_->setObjectName(QStringLiteral("guideButton"));
    operationGuideButton_->setToolTip(
        QStringLiteral("打开完整操作说明：手势、调校、校准、快捷键、截图隐私和异常处理"));
    operationGuideButton_->setCursor(Qt::PointingHandCursor);
    reliabilityLayout->addWidget(operationGuideButton_);
    onboardingButton_ = new QPushButton(
        QStringLiteral("重看新手引导"), reliabilityCard);
    onboardingButton_->setObjectName(QStringLiteral("secondaryButton"));
    onboardingButton_->setToolTip(
        QStringLiteral("重新播放四步上手引导：放松解锁 → 握拳聚集 → 张掌爆炸 → 冻结捏合"));
    onboardingButton_->setCursor(Qt::PointingHandCursor);
    reliabilityLayout->addWidget(onboardingButton_);
    oneHandCheck_ = new QCheckBox(QStringLiteral("单手模式 · 单手完成全部动作"), reliabilityCard);
    oneHandCheck_->setToolTip(QStringLiteral(
        "开启后一只手即可解锁、握拳聚集、张掌爆炸与捏合抓取；关闭恢复双手分工。"
        "切换模式后需要重新中性解锁。"));
    reliabilityLayout->addWidget(oneHandCheck_);
    root->addWidget(reliabilityCard);

    auto* visualCard = new QFrame(this);
    visualCard->setObjectName(QStringLiteral("panelCard"));
    auto* visualLayout = new QVBoxLayout(visualCard);
    visualLayout->setContentsMargins(14, 13, 14, 14);
    visualLayout->setSpacing(8);
    auto* visualTitle = new QLabel(QStringLiteral("画面与手感"), visualCard);
    visualTitle->setObjectName(QStringLiteral("sectionTitle"));
    visualLayout->addWidget(visualTitle);
    auto* visualHint = new QLabel(QStringLiteral("按当前摄像头画面轻调，不必追满参数。"), visualCard);
    visualHint->setObjectName(QStringLiteral("sectionHint"));
    visualHint->setWordWrap(true);
    visualLayout->addWidget(visualHint);

    occlusionCheck_ = new QCheckBox(QStringLiteral("人体遮挡 · 后景粒子与光晕"), visualCard);
    occlusionCheck_->setToolTip(QStringLiteral("关闭后所有粒子都会显示在人物前方"));
    visualLayout->addWidget(occlusionCheck_);

    pureBlackCheck_ = new QCheckBox(QStringLiteral("纯黑星空 · 隐藏摄像头画面"), visualCard);
    pureBlackCheck_->setToolTip(QStringLiteral(
        "开启后画面只有纯黑底与星空粒子，不显示人物和房间；关掉可切回摄像头画面。"
        "纯黑模式下按 D 才显示骨架与诊断行。"));
    visualLayout->addWidget(pureBlackCheck_);

    auto* presetRow = new QHBoxLayout();
    presetRow->setContentsMargins(0, 0, 0, 0);
    auto* presetLabel = new QLabel(QStringLiteral("画面预设"), visualCard);
    presetLabel->setObjectName(QStringLiteral("sliderTitle"));
    presetCombo_ = new QComboBox(visualCard);
    presetCombo_->setToolTip(
        QStringLiteral("一键切换整体观感；会覆盖画面类滑杆，不改动甩出灵敏度、遮挡、渲染后端与沉浸设置"));
    presetCombo_->addItem(QStringLiteral("星云 · 默认"), static_cast<int>(particles::VisualPreset::Nebula));
    presetCombo_->addItem(QStringLiteral("水墨 · 克制"), static_cast<int>(particles::VisualPreset::Ink));
    presetCombo_->addItem(QStringLiteral("极简 · 轻盈"), static_cast<int>(particles::VisualPreset::Minimal));
    presetCombo_->setStyleSheet(QStringLiteral(
        "QComboBox { color: #dce8f8; background: #17263d; border: 1px solid #2a4767; "
        "border-radius: 7px; padding: 4px 8px; } QComboBox QAbstractItemView { "
        "background: #101c30; color: #dce8f8; selection-background-color: #24596a; }"));
    presetRow->addWidget(presetLabel, 1);
    presetRow->addWidget(presetCombo_, 1);
    visualLayout->addLayout(presetRow);

    videoEnhancementCheck_ = new QCheckBox(
        QStringLiteral("自动曝光、肤色保护与清晰度校正"), visualCard);
    videoEnhancementCheck_->setToolTip(
        QStringLiteral("只处理显示副本；关闭后恢复未经校正的摄像头画面，不影响手势识别"));
    visualLayout->addWidget(videoEnhancementCheck_);

    auto* backendRow = new QHBoxLayout();
    backendRow->setContentsMargins(0, 0, 0, 0);
    auto* backendLabel = new QLabel(QStringLiteral("粒子渲染后端"), visualCard);
    backendLabel->setObjectName(QStringLiteral("sliderTitle"));
    rendererBackendCombo_ = new QComboBox(visualCard);
    rendererBackendCombo_->setToolTip(
        QStringLiteral("自动优先 D3D11 并在失败时回退 CPU；CPU 模式不会创建 GPU 设备"));
    rendererBackendCombo_->addItem(QStringLiteral("自动 · GPU 优先"),
                                   static_cast<int>(particles::RendererBackendChoice::Auto));
    rendererBackendCombo_->addItem(QStringLiteral("GPU · D3D11"),
                                   static_cast<int>(particles::RendererBackendChoice::Gpu));
    rendererBackendCombo_->addItem(QStringLiteral("CPU · 软件参考"),
                                   static_cast<int>(particles::RendererBackendChoice::Cpu));
    rendererBackendCombo_->setStyleSheet(QStringLiteral(
        "QComboBox { color: #dce8f8; background: #17263d; border: 1px solid #2a4767; "
        "border-radius: 7px; padding: 4px 8px; } QComboBox QAbstractItemView { "
        "background: #101c30; color: #dce8f8; selection-background-color: #24596a; }"));
    backendRow->addWidget(backendLabel, 1);
    backendRow->addWidget(rendererBackendCombo_, 1);
    visualLayout->addLayout(backendRow);

    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("粒子密度"), 45, 150,
        QStringLiteral("调整模拟粒子数量；低密度更清爽，高密度更有星海感"),
        densitySlider_, densityValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("球体大小"), 55, 150,
        QStringLiteral("调整握拳聚集后能量球的轨道半径与爆发尺度"),
        orbSlider_, orbValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("粒子大小"), 55, 145,
        QStringLiteral("调整单颗粒子在摄像头画面中的视觉尺寸"),
        particleSlider_, particleValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("甩出灵敏度"), 50, 200,
        QStringLiteral("越高越容易把能量球甩出，也更容易在冻结时抛动局部粒子"),
        flingSlider_, flingValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("Bloom 光晕"), 0, 150,
        QStringLiteral("光学柔化亮部并叠加三层模糊光晕，0 为关闭"),
        bloomSlider_, bloomValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("爆发拖尾"), 20, 150,
        QStringLiteral("控制聚集、飞行与爆发的渐隐拖尾强度"),
        trailSlider_, trailValue_));
    visualLayout->addWidget(createSliderRow(
        visualLayout, QStringLiteral("墨影景深与暗角"), 0, 110,
        QStringLiteral("保护人物，只对背景做柔化、降饱和和边缘压暗；0 为关闭"),
        cinematicSlider_, cinematicValue_));

    advancedToggle_ = new QToolButton(visualCard);
    advancedToggle_->setObjectName(QStringLiteral("advancedToggle"));
    advancedToggle_->setText(QStringLiteral("高级参数"));
    advancedToggle_->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    advancedToggle_->setArrowType(Qt::RightArrow);
    advancedToggle_->setCheckable(true);
    advancedToggle_->setChecked(false);
    advancedToggle_->setCursor(Qt::PointingHandCursor);
    advancedToggle_->setStyleSheet(QStringLiteral(
        "QToolButton { color: #9fb4ce; border: none; padding: 3px 0; font-size: 12px; }"
        "QToolButton:hover { color: #dffcff; }"));
    visualLayout->addWidget(advancedToggle_);

    advancedContent_ = new QWidget(visualCard);
    advancedContent_->setObjectName(QStringLiteral("advancedContent"));
    auto* advancedLayout = new QVBoxLayout(advancedContent_);
    advancedLayout->setContentsMargins(8, 0, 0, 0);
    advancedLayout->setSpacing(8);
    auto* advancedHint = new QLabel(
        QStringLiteral("仅在需要精调时展开；以下默认值与当前画面一致。"), advancedContent_);
    advancedHint->setObjectName(QStringLiteral("sectionHint"));
    advancedHint->setWordWrap(true);
    advancedLayout->addWidget(advancedHint);
    advancedLayout->addWidget(createSliderRow(
        advancedLayout, QStringLiteral("亮核能量"), 0, 200,
        QStringLiteral("聚集球心的亮核、冷色壳与外层光晕增益；1.00 为当前默认"),
        coreGlowSlider_, coreGlowValue_));
    advancedLayout->addWidget(createSliderRow(
        advancedLayout, QStringLiteral("冲击波强度"), 0, 180,
        QStringLiteral("爆发冲击波与中心闪光增益；1.00 为当前默认"),
        impactSlider_, impactValue_));
    advancedLayout->addWidget(createSliderRow(
        advancedLayout, QStringLiteral("近景光斑上限"), 8, 24,
        QStringLiteral("近景 bokeh 的支持半径上限，随“粒子大小”等比缩放；14 px 为当前默认"),
        nearBokehSlider_, nearBokehValue_));
    nearBokehSlider_->setPageStep(1);
    restoreVisualButton_ = new QPushButton(QStringLiteral("恢复画面默认"), advancedContent_);
    restoreVisualButton_->setObjectName(QStringLiteral("secondaryButton"));
    restoreVisualButton_->setToolTip(
        QStringLiteral("重置全部画面参数和渲染后端，包括以上高级项；保留当前侧栏展开状态"));
    advancedLayout->addWidget(restoreVisualButton_);
    advancedContent_->setVisible(false);
    visualLayout->addWidget(advancedContent_);

    immersiveCheck_ = new QCheckBox(QStringLiteral("沉浸界面 · 默认隐藏调校栏"), visualCard);
    immersiveCheck_->setToolTip(QStringLiteral("开启后按 H 可随时呼出调校侧栏；骨架只在诊断与校准时显示"));
    visualLayout->addWidget(immersiveCheck_);
    root->addWidget(visualCard);

    auto* calibrationCard = new QFrame(this);
    calibrationCard->setObjectName(QStringLiteral("panelCard"));
    auto* calibrationLayout = new QVBoxLayout(calibrationCard);
    calibrationLayout->setContentsMargins(14, 13, 14, 14);
    calibrationLayout->setSpacing(8);
    auto* calibrationHeader = new QHBoxLayout();
    auto* calibrationTitle = new QLabel(QStringLiteral("个人手势校准"), calibrationCard);
    calibrationTitle->setObjectName(QStringLiteral("sectionTitle"));
    calibrationHeader->addWidget(calibrationTitle);
    calibrationHeader->addStretch(1);
    calibrationBadge_ = new QLabel(QStringLiteral("默认阈值"), calibrationCard);
    calibrationBadge_->setObjectName(QStringLiteral("calibrationBadge"));
    calibrationBadge_->setProperty("personal", false);
    calibrationHeader->addWidget(calibrationBadge_);
    calibrationLayout->addLayout(calibrationHeader);

    calibrationHint_ = new QLabel(
        QStringLiteral("每次只伸出一只手，依次采集握拳、张掌和捏合。"), calibrationCard);
    calibrationHint_->setObjectName(QStringLiteral("calibrationHint"));
    calibrationHint_->setWordWrap(true);
    calibrationHint_->setMinimumHeight(32);
    calibrationLayout->addWidget(calibrationHint_);

    calibrationProgress_ = new QProgressBar(calibrationCard);
    calibrationProgress_->setRange(0, 100);
    calibrationProgress_->setValue(0);
    calibrationProgress_->setTextVisible(false);
    calibrationLayout->addWidget(calibrationProgress_);

    calibrationLayout->addWidget(createCaptureRow(
        calibrationLayout, QStringLiteral("握拳"), QStringLiteral("四指收拢，拇指自然贴身"), 1));
    calibrationLayout->addWidget(createCaptureRow(
        calibrationLayout, QStringLiteral("张掌"), QStringLiteral("五指展开，掌心朝向镜头"), 2));
    calibrationLayout->addWidget(createCaptureRow(
        calibrationLayout, QStringLiteral("捏合"), QStringLiteral("拇指与食指轻碰，其余手指放松"), 3));

    auto* actionRow = new QHBoxLayout();
    actionRow->setSpacing(8);
    applyButton_ = new QPushButton(QStringLiteral("应用个人阈值"), calibrationCard);
    applyButton_->setObjectName(QStringLiteral("primaryButton"));
    applyButton_->setEnabled(false);
    resetButton_ = new QPushButton(QStringLiteral("恢复默认"), calibrationCard);
    resetButton_->setObjectName(QStringLiteral("secondaryButton"));
    resetButton_->setEnabled(false);
    actionRow->addWidget(applyButton_, 2);
    actionRow->addWidget(resetButton_, 1);
    calibrationLayout->addLayout(actionRow);

    calibrationSummary_ = new QLabel(calibrationCard);
    calibrationSummary_->setObjectName(QStringLiteral("calibrationSummary"));
    calibrationSummary_->setWordWrap(true);
    calibrationSummary_->setText(QStringLiteral("采集完成后会给出保守的个人阈值微调；原始样本只保存在本机。"));
    calibrationLayout->addWidget(calibrationSummary_);
    root->addWidget(calibrationCard);

    auto* footer = new QLabel(QStringLiteral("H 调校  ·  D 诊断  ·  F11 全屏  ·  S 切换左右手"), this);
    footer->setObjectName(QStringLiteral("footerHint"));
    footer->setAlignment(Qt::AlignCenter);
    root->addWidget(footer);
    root->addStretch(1);

    connect(densitySlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.densityScale = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(orbSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.orbSizeScale = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(particleSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.particleSizeScale = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(flingSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.flingSensitivity = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(bloomSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.bloomStrength = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(trailSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.trailStrength = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(cinematicSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.cinematicStrength = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(coreGlowSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.coreGlow = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(impactSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.impactStrength = static_cast<float>(value) / 100.0F;
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(nearBokehSlider_, &QSlider::valueChanged, this, [this](int value) {
        if (updating_) return;
        tuning_.nearBokehRadiusPx = static_cast<float>(value);
        updateTuningLabels();
        emit visualTuningChanged(tuning_);
    });
    connect(advancedToggle_, &QToolButton::toggled, this, [this](bool checked) {
        advancedContent_->setVisible(checked);
        advancedToggle_->setArrowType(checked ? Qt::DownArrow : Qt::RightArrow);
    });
    connect(restoreVisualButton_, &QPushButton::clicked, this, [this]() {
        particles::VisualTuning defaults;
        // Resetting the picture must not hide the very panel being edited.
        defaults.immersivePresentation = tuning_.immersivePresentation;
        setVisualTuning(defaults);
        emit visualTuningChanged(tuning_);
    });
    connect(occlusionCheck_, &QCheckBox::toggled, this, [this](bool checked) {
        if (updating_) return;
        tuning_.occlusionEnabled = checked;
        emit visualTuningChanged(tuning_);
    });
    connect(pureBlackCheck_, &QCheckBox::toggled, this, [this](bool checked) {
        if (updating_) return;
        tuning_.pureBlackBackground = checked;
        emit visualTuningChanged(tuning_);
    });
    connect(videoEnhancementCheck_, &QCheckBox::toggled, this, [this](bool checked) {
        if (updating_) return;
        tuning_.videoEnhancementEnabled = checked;
        emit visualTuningChanged(tuning_);
    });
    connect(immersiveCheck_, &QCheckBox::toggled, this, [this](bool checked) {
        if (updating_) return;
        tuning_.immersivePresentation = checked;
        emit visualTuningChanged(tuning_);
    });
    connect(rendererBackendCombo_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (updating_ || index < 0) return;
        tuning_.rendererBackend = static_cast<particles::RendererBackendChoice>(
            rendererBackendCombo_->itemData(index).toInt());
        emit visualTuningChanged(tuning_);
    });
    connect(presetCombo_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (updating_ || index < 0) return;
        emit visualPresetRequested(presetCombo_->itemData(index).toInt());
    });
    connect(screenshotCheck_, &QCheckBox::toggled, this, [this](bool checked) {        screenshotStatus_->setText(checked
                                       ? QStringLiteral("本次运行截图保存：正在开启…")
                                       : QStringLiteral("本次运行截图保存：正在停止并等待已开始的写入…"));
        emit screenshotSavingChanged(checked);
    });
    connect(retryCameraButton_, &QPushButton::clicked,
            this, &ControlPanel::retryCameraRequested);
    connect(operationGuideButton_, &QPushButton::clicked,
            this, &ControlPanel::operationGuideRequested);
    connect(onboardingButton_, &QPushButton::clicked,
            this, &ControlPanel::onboardingRequested);
    connect(oneHandCheck_, &QCheckBox::toggled, this, [this](bool checked) {
        if (updating_) return;
        emit oneHandModeChanged(checked);
    });
    connect(applyButton_, &QPushButton::clicked, this, &ControlPanel::applyCalibrationRequested);
    connect(resetButton_, &QPushButton::clicked, this, &ControlPanel::resetCalibrationRequested);
    setVisualTuning(tuning_);
}

QWidget* ControlPanel::createSliderRow(QVBoxLayout* layout, const QString& title,
                                       int minimum, int maximum, const QString& tooltip,
                                       QSlider*& slider, QLabel*& valueLabel) {
    QWidget* container = layout->parentWidget();
    auto* row = new QWidget(container);
    row->setToolTip(tooltip);
    auto* rowLayout = new QVBoxLayout(row);
    rowLayout->setContentsMargins(0, 0, 0, 0);
    rowLayout->setSpacing(2);
    auto* labelRow = new QHBoxLayout();
    labelRow->setContentsMargins(0, 0, 0, 0);
    auto* name = new QLabel(title, row);
    name->setObjectName(QStringLiteral("sliderTitle"));
    valueLabel = new QLabel(row);
    valueLabel->setObjectName(QStringLiteral("valueLabel"));
    valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    labelRow->addWidget(name);
    labelRow->addStretch(1);
    labelRow->addWidget(valueLabel);
    rowLayout->addLayout(labelRow);
    slider = new QSlider(Qt::Horizontal, row);
    slider->setRange(minimum, maximum);
    slider->setSingleStep(1);
    slider->setPageStep(5);
    rowLayout->addWidget(slider);
    return row;
}

QWidget* ControlPanel::createCaptureRow(QVBoxLayout* layout, const QString& title,
                                        const QString& subtitle, int postureCode) {
    QWidget* container = layout->parentWidget();
    auto* row = new QWidget(container);
    auto* rowLayout = new QHBoxLayout(row);
    rowLayout->setContentsMargins(0, 1, 0, 1);
    rowLayout->setSpacing(7);
    auto* textLayout = new QVBoxLayout();
    textLayout->setContentsMargins(0, 0, 0, 0);
    textLayout->setSpacing(0);
    auto* titleLabel = new QLabel(title, row);
    titleLabel->setObjectName(QStringLiteral("captureTitle"));
    auto* subtitleLabel = new QLabel(subtitle, row);
    subtitleLabel->setObjectName(QStringLiteral("captureSubtitle"));
    textLayout->addWidget(titleLabel);
    textLayout->addWidget(subtitleLabel);
    rowLayout->addLayout(textLayout, 1);
    auto* count = new QLabel(QStringLiteral("有效 0 · 拒绝 0"), row);
    count->setObjectName(QStringLiteral("countLabel"));
    count->setMinimumWidth(94);
    count->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    rowLayout->addWidget(count);
    auto* button = new QPushButton(QStringLiteral("采集"), row);
    button->setObjectName(QStringLiteral("captureButton"));
    button->setProperty("active", false);
    button->setCursor(Qt::PointingHandCursor);
    button->setFixedWidth(78);
    connect(button, &QPushButton::clicked, this, [this, postureCode]() {
        emit captureRequested(postureCode);
    });
    rowLayout->addWidget(button);
    const int index = postureCode - 1;
    if (index >= 0 && index < 3) {
        captureButtons_[static_cast<std::size_t>(index)] = button;
        captureCounts_[static_cast<std::size_t>(index)] = count;
        captureRejectedCounts_[static_cast<std::size_t>(index)] = count;
    }
    return row;
}

void ControlPanel::setVisualTuning(const particles::VisualTuning& tuning) {
    tuning_ = tuning;
    updating_ = true;
    densitySlider_->setValue(static_cast<int>(std::lround(tuning_.densityScale * 100.0F)));
    orbSlider_->setValue(static_cast<int>(std::lround(tuning_.orbSizeScale * 100.0F)));
    particleSlider_->setValue(static_cast<int>(std::lround(tuning_.particleSizeScale * 100.0F)));
    flingSlider_->setValue(static_cast<int>(std::lround(tuning_.flingSensitivity * 100.0F)));
    bloomSlider_->setValue(static_cast<int>(std::lround(tuning_.bloomStrength * 100.0F)));
    trailSlider_->setValue(static_cast<int>(std::lround(tuning_.trailStrength * 100.0F)));
    cinematicSlider_->setValue(static_cast<int>(std::lround(tuning_.cinematicStrength * 100.0F)));
    coreGlowSlider_->setValue(static_cast<int>(std::lround(tuning_.coreGlow * 100.0F)));
    impactSlider_->setValue(static_cast<int>(std::lround(tuning_.impactStrength * 100.0F)));
    nearBokehSlider_->setValue(static_cast<int>(std::lround(tuning_.nearBokehRadiusPx)));
    occlusionCheck_->setChecked(tuning_.occlusionEnabled);
    if (pureBlackCheck_ != nullptr) {
        pureBlackCheck_->setChecked(tuning_.pureBlackBackground);
    }
    videoEnhancementCheck_->setChecked(tuning_.videoEnhancementEnabled);
    immersiveCheck_->setChecked(tuning_.immersivePresentation);
    rendererBackendCombo_->setCurrentIndex(std::max(
        0, rendererBackendCombo_->findData(static_cast<int>(tuning_.rendererBackend))));
    updating_ = false;
    updateTuningLabels();
}

void ControlPanel::setVisualPreset(int presetCode) {
    if (presetCombo_ == nullptr) {
        return;
    }
    updating_ = true;
    presetCombo_->setCurrentIndex(
        std::max(0, presetCombo_->findData(presetCode)));
    updating_ = false;
}

void ControlPanel::setOneHandMode(bool enabled) {
    if (oneHandCheck_ == nullptr) {
        return;
    }
    updating_ = true;
    oneHandCheck_->setChecked(enabled);
    updating_ = false;
}

void ControlPanel::updateTuningLabels() {
    densityValue_->setText(QStringLiteral("%1 粒")
                               .arg(static_cast<int>(std::lround(5000.0F * tuning_.densityScale))));
    orbValue_->setText(QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.orbSizeScale * 100.0F))));
    particleValue_->setText(QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.particleSizeScale * 100.0F))));
    flingValue_->setText(QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.flingSensitivity * 100.0F))));
    bloomValue_->setText(tuning_.bloomStrength <= 0.005F
                             ? QStringLiteral("关闭")
                             : QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.bloomStrength * 100.0F))));
    trailValue_->setText(tuning_.trailStrength <= 0.02F
                             ? QStringLiteral("关闭")
                             : QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.trailStrength * 100.0F))));
    cinematicValue_->setText(tuning_.cinematicStrength <= 0.005F
                                 ? QStringLiteral("关闭")
                                 : QStringLiteral("%1%").arg(static_cast<int>(std::lround(tuning_.cinematicStrength * 100.0F))));
    coreGlowValue_->setText(QStringLiteral("%1×").arg(tuning_.coreGlow, 0, 'f', 2));
    impactValue_->setText(QStringLiteral("%1×").arg(tuning_.impactStrength, 0, 'f', 2));
    nearBokehValue_->setText(QStringLiteral("%1 px")
                                 .arg(static_cast<int>(std::lround(tuning_.nearBokehRadiusPx))));
}

void ControlPanel::setCalibrationStatus(const QString& phase, double progress,
                                        int fistCount, int fistRejected,
                                        int openCount, int openRejected,
                                        int pinchCount, int pinchRejected,
                                        bool canApply, const QString& hint) {
    activeCaptureCode_ = phase == QStringLiteral("fist")
                             ? 1
                             : phase == QStringLiteral("open")
                                   ? 2
                                   : phase == QStringLiteral("pinch") ? 3 : 0;
    activeProgress_ = std::clamp(progress, 0.0, 1.0);
    counts_[0] = std::max(0, fistCount);
    counts_[1] = std::max(0, openCount);
    counts_[2] = std::max(0, pinchCount);
    rejected_[0] = std::max(0, fistRejected);
    rejected_[1] = std::max(0, openRejected);
    rejected_[2] = std::max(0, pinchRejected);
    canApply_ = canApply;
    if (!hint.isEmpty()) {
        calibrationHint_->setText(hint);
    }
    updateCalibrationControls();
}

void ControlPanel::setCameraState(const QString& state, const QString& message,
                                  bool retryAvailable) {
    cameraStatus_->setText(message);
    cameraStatus_->setProperty("state", state);
    repolish(cameraStatus_);
    retryCameraButton_->setEnabled(retryAvailable);
}

void ControlPanel::setScreenshotState(bool enabled, const QString& message) {
    screenshotStatus_->setText(message);
    screenshotStatus_->setProperty("enabled", enabled);
    repolish(screenshotStatus_);
}

void ControlPanel::setCalibrationProfile(const QString& summary, bool personal) {
    personalProfile_ = personal;
    calibrationBadge_->setText(personal ? QStringLiteral("个人档已应用")
                                        : QStringLiteral("默认阈值"));
    calibrationBadge_->setProperty("personal", personal);
    repolish(calibrationBadge_);
    if (!summary.isEmpty()) {
        calibrationSummary_->setText(summary);
    }
    updateCalibrationControls();
}

void ControlPanel::updateCalibrationControls() {
    const bool capturing = activeCaptureCode_ != 0;
    calibrationProgress_->setValue(static_cast<int>(std::lround(activeProgress_ * 100.0)));
    for (int i = 0; i < 3; ++i) {
        QPushButton* button = captureButtons_[static_cast<std::size_t>(i)];
        QLabel* count = captureCounts_[static_cast<std::size_t>(i)];
        const int code = i + 1;
        if (button == nullptr || count == nullptr) {
            continue;
        }
        count->setText(QStringLiteral("有效 %1 · 拒绝 %2")
                           .arg(counts_[static_cast<std::size_t>(i)])
                           .arg(rejected_[static_cast<std::size_t>(i)]));
        button->setEnabled(!capturing);
        const bool active = capturing && activeCaptureCode_ == code;
        button->setProperty("active", active);
        button->setText(active ? QStringLiteral("%1%").arg(static_cast<int>(std::lround(activeProgress_ * 100.0)))
                               : (counts_[static_cast<std::size_t>(i)] > 0 ||
                                          rejected_[static_cast<std::size_t>(i)] > 0
                                      ? QStringLiteral("重采")
                                      : QStringLiteral("采集")));
        repolish(button);
    }
    applyButton_->setEnabled(!capturing && canApply_);
    const bool hasAnySamples = std::any_of(counts_.begin(), counts_.end(),
                                           [](int count) { return count > 0; });
    const bool hasRejected = std::any_of(rejected_.begin(), rejected_.end(),
                                         [](int count) { return count > 0; });
    resetButton_->setEnabled(!capturing &&
                             (personalProfile_ || canApply_ || hasAnySamples || hasRejected));
}

void ControlPanel::repolish(QWidget* widget) {
    if (widget == nullptr) {
        return;
    }
    widget->style()->unpolish(widget);
    widget->style()->polish(widget);
    widget->update();
}

}  // namespace aether::app
