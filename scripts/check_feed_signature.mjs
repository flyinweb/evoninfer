// Sparkle signs the exact XML prefix and appends the Ed25519 signature and its byte count.
import { createPublicKey, verify } from "node:crypto";
import { readFileSync } from "node:fs";

const [publicKey, feedPath, imagePath, imageSignature] = process.argv.slice(2);
const key = createPublicKey({
  key: { kty: "OKP", crv: "Ed25519", x: Buffer.from(publicKey, "base64").toString("base64url") },
  format: "jwk",
});
const feed = readFileSync(feedPath);
const start = feed.lastIndexOf("<!-- sparkle-signatures:");
const trailer = feed.subarray(start).toString("ascii");
const match = /^<!-- sparkle-signatures:\nedSignature: ([A-Za-z0-9+/]{86}==)\nlength: (\d+)\n-->\n?$/.exec(trailer);
if (!match || start !== Number(match[2]) || !verify(null, feed.subarray(0, start), key, Buffer.from(match[1], "base64"))) {
  throw new Error("Appcast signature does not match the client trust root");
}
if (imagePath && !verify(null, readFileSync(imagePath), key, Buffer.from(imageSignature, "base64"))) {
  throw new Error("Signed enclosure does not match the final installer bytes");
}
