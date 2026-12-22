import SwiftUI
import Foundation
import UIKit

@main
struct SpotDiffApp: App {
    init() {
        let args = ProcessInfo.processInfo.arguments
        if args.contains("--e2e-annotate") {
            Self.runE2E()
            exit(0)
        }
    }

    private static func runE2E() {
        print("E2E start app=\(Bundle.main.bundleIdentifier ?? "?") cv-bridge ready")
        let items = ["diag_door698", "diag_q90"]
        for name in items {
            guard let url = Bundle.main.url(forResource: name, withExtension: "jpg"),
                  let data = try? Data(contentsOf: url) else {
                print("E2E \(name): missing bundled image")
                continue
            }
            print("E2E \(name): raw bytes=\(data.count)")
            runCase(label: "\(name)/raw", data: data)
            if let img = UIImage(data: data) {
                let size = img.size
                print("E2E \(name): UIImage size=\(Int(size.width))x\(Int(size.height)) scale=\(img.scale)")
                if let q80 = img.jpegData(compressionQuality: 0.8) {
                    print("E2E \(name): reencoded q80 bytes=\(q80.count)")
                    runCase(label: "\(name)/q80", data: q80)
                }
                if let q60 = img.jpegData(compressionQuality: 0.6) {
                    print("E2E \(name): reencoded q60 bytes=\(q60.count)")
                    runCase(label: "\(name)/q60", data: q60)
                }
            }
        }
        print("E2E done")
    }

    private static func runCase(label: String, data: Data) {
        let out = SDSpotDiff.annotateData(data, useOverlay: true, drawAll: false, rectMode: false)
        guard let r = out.result else {
            print("E2E \(label): ERROR \(out.errorMessage ?? "nil")")
            return
        }
        var lines: [String] = []
        for s in r.spots where !s.existing || (abs(s.cx - 360) < 80 && abs(s.cy - 710) < 80) {
            lines.append(String(format: "(%.1f,%.1f r=%.1f raw=%ld peak=%.1f parts=%ld small=%d ex=%d)",
                                s.cx, s.cy, s.radius, s.rawPixels, s.peak, s.parts, s.small ? 1 : 0, s.existing ? 1 : 0))
        }
        print("E2E \(label): total=\(r.totalCount) new=\(r.newCount) existing=\(r.existingCount) slotsValid=\(r.slotsValid) slots=(\(r.slotTotal),\(r.slotCheck),\(r.slotQuestion)) ringsRec=\(r.ringsRecovered) rescued=\(r.rescuedCount) trimmed=\(r.trimmedCount) info=\(r.slotInfo) ms=\(Int(r.elapsedMs))")
        print("E2E \(label): spots \(lines.joined(separator: " | "))")
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
