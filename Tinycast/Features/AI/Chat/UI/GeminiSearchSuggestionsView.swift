import AppKit
import SwiftUI
import WebKit

struct GeminiSearchSuggestionsView: View {
    let suggestions: [String]

    var body: some View {
        Widget(suggestions: suggestions)
            .frame(height: 64)
    }

    private struct Widget: NSViewRepresentable {
        let suggestions: [String]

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
            guard context.coordinator.suggestions != suggestions else { return }
            context.coordinator.suggestions = suggestions
            let groups = suggestions.map {
                "<div><template shadowrootmode=\"closed\">\($0)</template></div>"
            }.joined()
            let document = """
                <!doctype html><html><head><meta charset="utf-8">
                <meta name="color-scheme" content="light dark">
                <meta http-equiv="Content-Security-Policy"
                    content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
                <style>
                    body { margin: 0; }
                    main { display: flex; align-items: start; gap: 8px; width: max-content; min-width: 100%; }
                    main > div { flex: none; }
                    main > div:only-child { flex-grow: 1; }
                </style></head><body><main>\(groups)</main></body></html>
                """
            webView.loadHTMLString(document, baseURL: nil)
        }
    }

    @MainActor
    private final class NavigationPolicy: NSObject, WKNavigationDelegate {
        var suggestions: [String] = []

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
