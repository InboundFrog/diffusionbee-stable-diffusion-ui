// Main-process guard for renderer-supplied paths: resolves p against dir and returns it only if it stays inside dir.
const path = require('path')

function confine_path(dir, p) {
    const root = path.resolve(dir)
    const r = path.resolve(root, String(p))
    if (!r.startsWith(root + path.sep))
        throw new Error(`refusing path outside ${root}: ${p}`)
    return r
}

module.exports = confine_path
