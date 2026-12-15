// Called only by the human-facing requestPermission method of the Mac helper.
// The process that will use the grant must also be the process requesting it.
import AppKit
@preconcurrency import ApplicationServices

@MainActor
enum WorkPermissionRequest {
    static func prompt(_ permission: String) throws {
        switch permission {
        case "accessibility":
            if !AXIsProcessTrusted() {
                let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
                _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
            }
        case "screenRecording":
            if !CGPreflightScreenCaptureAccess() {
                _ = CGRequestScreenCaptureAccess()
            }
        default:
            throw RequestParameters.invalid("Unknown Mac permission")
        }
    }
}
