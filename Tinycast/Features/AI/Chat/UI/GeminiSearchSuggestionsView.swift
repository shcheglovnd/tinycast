import AppKit
import SwiftUI
import WebKit

struct GeminiSearchSuggestionsView: View {
    let html: String

    var body: some View {
        Widget(html: html)
            .frame(height: 64)
    }

    private struct Widget: NSViewRepresentable {
        let html: String

        func makeCoordinator() -> NavigationPolicy { NavigationPolicy() }

        func makeNSView(context: Context) -> WKWebView {
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            configuration.defaultWebpagePreferences.allowsContentJavaScript = false
            let webView = WKWebView(frame: .zero, configuration: configuration)
            webView.navigationDelegate = context.coordinator
            webView.underPageBackgroundColor = .clear
            return webView
        }

        func updateNSView(_ webView: WKWebView, context: Context) {
            guard context.coordinator.currentHTML != html else { return }
            context.coordinator.currentHTML = html
            let document = """
                <!doctype html><html><head><meta charset="utf-8">
                <meta name="color-scheme" content="light dark">
                <meta http-equiv="Content-Security-Policy"
                    content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
                <style>body { margin: 0; }</style></head><body>\(html)</body></html>
                """
            webView.loadHTMLString(document, baseURL: nil)
        }
    }

    @MainActor
    private final class NavigationPolicy: NSObject, WKNavigationDelegate {
        var currentHTML: String?

        func webView(
            _ webView: WKWebView, decidePolicyFor action: WKNavigationAction
        ) async -> WKNavigationActionPolicy {
            guard let url = action.request.url else { return .cancel }
            if url.absoluteString == "about:blank", action.navigationType == .other { return .allow }
            if action.navigationType == .linkActivated, url.scheme == "https", url.host() != nil {
                NSWorkspace.shared.open(url)
            }
            return .cancel
        }
    }
}
