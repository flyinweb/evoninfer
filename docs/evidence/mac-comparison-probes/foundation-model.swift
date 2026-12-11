import Foundation
import FoundationModels

// Read the framework's own availability decision before opening a model session.
let model = SystemLanguageModel.default
switch model.availability {
case .available:
    print("availability=available")
    let reply = try await LanguageModelSession(model: model)
        .respond(to: "Reply with the single word CEDAR.")
    print("reply=" + reply.content.trimmingCharacters(in: .whitespacesAndNewlines))
case .unavailable(let reason):
    switch reason {
    case .appleIntelligenceNotEnabled: print("availability=appleIntelligenceNotEnabled")
    case .deviceNotEligible: print("availability=deviceNotEligible")
    case .modelNotReady: print("availability=modelNotReady")
    @unknown default: print("availability=unavailable (unknown reason)")
    }
@unknown default:
    print("availability=unknown")
}
