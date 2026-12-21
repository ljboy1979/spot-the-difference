import SwiftUI
import Foundation

@main
struct SpotDiffApp: App {
    init() {
        if ProcessInfo.processInfo.arguments.contains("--diag-slots") {
            if let url = Bundle.main.url(forResource: "diag_newcliff", withExtension: "jpg"),
               let data = try? Data(contentsOf: url) {
                let out = SDSpotDiff.annotateData(data, useOverlay: true, drawAll: false, rectMode: false)
                if let r = out.result {
                    print("DIAG spots=\(r.totalCount) new=\(r.newCount) slotsValid=\(r.slotsValid) total=\(r.slotTotal) check=\(r.slotCheck) q=\(r.slotQuestion) panelA=(\(r.panelAX0),\(r.panelAY0),\(r.panelAX1),\(r.panelAY1)) posAyUnknown")
                } else {
                    print("DIAG error='\(out.errorMessage ?? "")'")
                }
            } else {
                print("DIAG missing bundled image")
            }
            fflush(stdout)
            exit(0)
        }
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}