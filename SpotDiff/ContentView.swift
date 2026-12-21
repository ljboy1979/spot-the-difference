import SwiftUI
import UIKit
import PhotosUI
import Photos
import UniformTypeIdentifiers

struct ContentView: View {
    @State private var sourceData: Data?
    @State private var annotatedData: Data?
    @State private var annotatedImage: UIImage?
    @State private var result: SDResult?
    @State private var errorText: String?
    @State private var noticeText: String?
    @State private var isWorking = false

    @State private var photoItem: PhotosPickerItem?
    @State private var showFileImporter = false

    private var appVersion: String {
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"
        return "v\(version) (\(build))"
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color(uiColor: .systemGroupedBackground).ignoresSafeArea()
                imageArea
                    .padding(.horizontal, 12)
                    .padding(.top, 12)
            }
            .navigationTitle("找茬标注")
            .navigationBarTitleDisplayMode(.inline)
            .safeAreaInset(edge: .bottom, spacing: 0) {
                bottomPanel
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.image],
                allowsMultipleSelection: false
            ) { outcome in
                handleFileImport(outcome)
            }
            .onChange(of: photoItem) { item in
                loadPhotoItem(item)
            }
        }
    }

    // MARK: - Image area

    @ViewBuilder
    private var imageArea: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color(uiColor: .secondarySystemGroupedBackground))

            if let image = annotatedImage {
                ZoomableImageView(image: image)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            } else {
                VStack(spacing: 14) {
                    Image(systemName: "photo.badge.magnifyingglass")
                        .font(.system(size: 54))
                        .foregroundColor(.secondary)
                    Text("选择找茬截图")
                        .font(.headline)
                    Text("自动裁剪上下两幅画面、对齐并圈出差异\n支持相册 / 文件，可双指缩放查看")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                        .lineSpacing(3)
                }
                .padding(24)
            }

            if isWorking {
                VStack(spacing: 10) {
                    ProgressView()
                        .scaleEffect(1.15)
                    Text("检测中…")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                .padding(18)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.primary.opacity(0.06), lineWidth: 1)
        )
    }

    // MARK: - Bottom controls

    private var bottomPanel: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                PhotosPicker(selection: $photoItem, matching: .images) {
                    Label("相册", systemImage: "photo.on.rectangle")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)

                Button {
                    showFileImporter = true
                } label: {
                    Label("文件", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)

                Spacer()

                Button {
                    saveToPhotos()
                } label: {
                    Label("保存", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
                .disabled(annotatedData == nil || isWorking)
            }

            if let errorText = errorText {
                Text(errorText)
                    .font(.footnote)
                    .foregroundColor(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else if let noticeText = noticeText {
                Text(noticeText)
                    .font(.footnote)
                    .foregroundColor(.green)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if let r = result {
                summaryView(r)
            } else {
                Text("新差异用红圈标出；已有绿圈的差异不再重复标记。\n版本 \(appVersion)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(.ultraThinMaterial)
        .overlay(alignment: .top) {
            Divider().opacity(0.5)
        }
    }

    private func summaryView(_ r: SDResult) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                // 有槽位时总数 = 游戏已找到的槽位数 + 本次新检出的差异数；否则用检测到的总差异数
                let totalShown = r.slotsValid ? (r.slotCheck + r.newCount) : r.totalCount
                Text("新检出 \(r.newCount) 处 / 共 \(totalShown) 处")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text(String(format: "%.0f ms", r.elapsedMs))
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .monospacedDigit()
            }

            if r.slotsValid {
                let mismatch = r.slotQuestion != r.newCount
                Text("顶部槽位：? 待找 \(r.slotQuestion) · ✓ 已找到 \(r.slotCheck)（共 \(r.slotTotal)）"
                     + (mismatch ? "  ⚠ 数量不一致" : ""))
                    .font(.caption)
                    .foregroundColor(mismatch ? .orange : .secondary)
            } else {
                Text("顶部状态条：未识别到槽位" + (r.slotInfo.isEmpty ? "" : "（\(r.slotInfo)）"))
                    .font(.caption)
                    .foregroundColor(.secondary)
            }

            Text("版本 \(appVersion)")
                .font(.caption2)
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Actions

    private func loadPhotoItem(_ item: PhotosPickerItem?) {
        guard let item = item else { return }
        errorText = nil
        noticeText = nil
        Task {
            do {
                if let data = try await item.loadTransferable(type: Data.self) {
                    DispatchQueue.main.async {
                        self.runDetection(data)
                    }
                } else {
                    DispatchQueue.main.async {
                        self.errorText = "无法从相册读取图片数据"
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.errorText = "读取相册图片失败：\(error.localizedDescription)"
                }
            }
        }
    }

    private func handleFileImport(_ outcome: Result<[URL], Error>) {
        switch outcome {
        case .failure(let error):
            errorText = "选择文件失败：\(error.localizedDescription)"
        case .success(let urls):
            guard let url = urls.first else { return }
            let scoped = url.startAccessingSecurityScopedResource()
            defer {
                if scoped { url.stopAccessingSecurityScopedResource() }
            }
            do {
                let data = try Data(contentsOf: url)
                runDetection(data)
            } catch {
                errorText = "读取文件失败：\(error.localizedDescription)"
            }
        }
    }

    private func runDetection(_ data: Data) {
        sourceData = data
        errorText = nil
        noticeText = nil
        isWorking = true

        DispatchQueue.global(qos: .userInitiated).async {
            // 固定默认行为：屏蔽原有绿圈 → 只把未圈出的新差异画成红圈
            let out = SDSpotDiff.annotateData(data,
                                              useOverlay: true,
                                              drawAll: false,
                                              rectMode: false)
            DispatchQueue.main.async {
                self.isWorking = false
                if let message = out.errorMessage {
                    self.errorText = message
                    return
                }
                guard let annotated = out.annotatedData,
                      let img = UIImage(data: annotated) else {
                    self.errorText = "标注结果解码失败"
                    return
                }
                self.annotatedData = annotated
                self.annotatedImage = img
                self.result = out.result
            }
        }
    }

    private func saveToPhotos() {
        guard let data = annotatedData, let image = UIImage(data: data) else { return }
        errorText = nil
        noticeText = nil
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    self.errorText = "没有相册写入权限，请在系统设置中允许"
                }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAsset(from: image)
            }) { success, error in
                DispatchQueue.main.async {
                    if success {
                        self.noticeText = "已保存到相册"
                    } else {
                        self.errorText = "保存失败：\(error?.localizedDescription ?? "未知错误")"
                    }
                }
            }
        }
    }
}