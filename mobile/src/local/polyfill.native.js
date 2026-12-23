/** Polyfill minimal pour Hermes (React Native) : jpeg-js attend un `Buffer` global. */
import { Buffer } from "buffer";

if (typeof globalThis.Buffer === "undefined") {
  globalThis.Buffer = Buffer;
}
