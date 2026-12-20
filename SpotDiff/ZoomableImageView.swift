import SwiftUI
import UIKit

/// Pinch-zoomable, double-tap-zoomable image view backed by UIScrollView.
struct ZoomableImageView: UIViewRepresentable {
    let image: UIImage

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> ZoomScrollView {
        let scrollView = ZoomScrollView()
        scrollView.delegate = context.coordinator
        scrollView.minimumZoomScale = 1.0
        scrollView.maximumZoomScale = 8.0
        scrollView.bouncesZoom = true
        scrollView.showsVerticalScrollIndicator = false
        scrollView.showsHorizontalScrollIndicator = false
        scrollView.backgroundColor = .clear

        let imageView = UIImageView(image: image)
        imageView.contentMode = .scaleAspectFit
        imageView.backgroundColor = .clear
        imageView.isUserInteractionEnabled = true
        scrollView.addSubview(imageView)
        scrollView.contentImageView = imageView
        context.coordinator.imageView = imageView
        context.coordinator.image = image

        let doubleTap = UITapGestureRecognizer(target: context.coordinator,
                                               action: #selector(Coordinator.handleDoubleTap(_:)))
        doubleTap.numberOfTapsRequired = 2
        scrollView.addGestureRecognizer(doubleTap)
        context.coordinator.scrollView = scrollView
        return scrollView
    }

    func updateUIView(_ scrollView: ZoomScrollView, context: Context) {
        if context.coordinator.image != image {
            context.coordinator.image = image
            context.coordinator.imageView?.image = image
            scrollView.setZoomScale(1.0, animated: false)
        }
        scrollView.setNeedsLayout()
    }

    final class Coordinator: NSObject, UIScrollViewDelegate {
        weak var imageView: UIImageView?
        weak var scrollView: UIScrollView?
        var image: UIImage?

        func viewForZooming(in scrollView: UIScrollView) -> UIView? {
            return imageView
        }

        func scrollViewDidZoom(_ scrollView: UIScrollView) {
            centerImage(in: scrollView)
        }

        private func centerImage(in scrollView: UIScrollView) {
            guard let imageView = imageView else { return }
            let boundsSize = scrollView.bounds.size
            let frameSize = imageView.frame.size
            var frame = imageView.frame
            frame.origin.x = frameSize.width < boundsSize.width
                ? (boundsSize.width - frameSize.width) / 2.0 : 0.0
            frame.origin.y = frameSize.height < boundsSize.height
                ? (boundsSize.height - frameSize.height) / 2.0 : 0.0
            imageView.frame = frame
        }

        @objc func handleDoubleTap(_ recognizer: UITapGestureRecognizer) {
            guard let scrollView = scrollView else { return }
            if scrollView.zoomScale > scrollView.minimumZoomScale + 0.01 {
                scrollView.setZoomScale(scrollView.minimumZoomScale, animated: true)
            } else {
                let location = recognizer.location(in: imageView)
                let zoomScale: CGFloat = 3.0
                let width = scrollView.bounds.size.width / zoomScale
                let height = scrollView.bounds.size.height / zoomScale
                let rect = CGRect(x: location.x - width / 2.0,
                                  y: location.y - height / 2.0,
                                  width: width, height: height)
                scrollView.zoom(to: rect, animated: true)
            }
        }
    }
}

final class ZoomScrollView: UIScrollView {
    weak var contentImageView: UIImageView?

    override func layoutSubviews() {
        super.layoutSubviews()
        if let imageView = contentImageView, zoomScale == 1.0, !isZooming {
            if imageView.frame.size != bounds.size || imageView.frame.origin != .zero {
                imageView.frame = bounds
            }
            if contentSize != bounds.size {
                contentSize = bounds.size
            }
        }
    }
}