import { tmpdir } from "node:os";
import { join } from "node:path";

// Keep the publisher's temporary Git checkout short on Windows.
process.env.CACHE_DIR ??= join(tmpdir(), "cps-semisam-pages");

// Preserve build output bytes when Git stages them in the publishing checkout.
const next = Number(process.env.GIT_CONFIG_COUNT ?? 0);
process.env[`GIT_CONFIG_KEY_${next}`] = "core.autocrlf";
process.env[`GIT_CONFIG_VALUE_${next}`] = "false";
process.env.GIT_CONFIG_COUNT = String(next + 1);
