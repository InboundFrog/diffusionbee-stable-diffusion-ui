// Run: node src/confine_path.test.mjs
import assert from 'node:assert/strict'
import confine_path from './confine_path.js'

assert.equal(confine_path('/h/.db', 'data.json'), '/h/.db/data.json')
assert.equal(confine_path('/h/.db', '/h/.db/gguf/x.safetensors'), '/h/.db/gguf/x.safetensors')
for (const bad of ['../x', '/etc/passwd', '/h/.dbx/a', '/h/.db', 'a/../../x'])
    assert.throws(() => confine_path('/h/.db', bad), bad)
console.log('confine_path ok')
