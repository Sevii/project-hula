// Run one text-only Lua chunk inside Wasmoon's pinned Lua 5.4 WASM binary.
// No JS bridge or WASI environment. All system imports trap. Parent limits wall time.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const binary = readFileSync(process.argv[2]);
if (createHash("sha256").update(binary).digest("hex") !==
    "95f3f19ddb740125883bc41d5ec670cd0828e7b58c8bdad385323cbff497b55c") {
  throw Error("Expected wasmoon@1.16.0 dist/glue.wasm");
}
const module = new WebAssembly.Module(binary);
const imports = {env:{}, wasi_snapshot_preview1:{}};
for (const {module: namespace, name} of WebAssembly.Module.imports(module)) {
  imports[namespace][name] = () => {throw Error("Disabled host import " + name)};
}
imports.wasi_snapshot_preview1.environ_sizes_get = () => 0;
imports.wasi_snapshot_preview1.environ_get = () => 0;
const jump = Symbol();
Object.assign(imports.env, {
  emscripten_date_now: () => 0,
  emscripten_resize_heap: () => 0,
  _emscripten_throw_longjmp: () => {throw jump},
  invoke_vii(fn, a, b) {
    const stack = lua.stackSave();
    try {
      lua.__indirect_function_table.get(fn)(a,b);
    } catch(e) {
      lua.stackRestore(stack);
      if (e !== jump) throw e;
      lua.setThrew(1,0);
    }
  }
});
const lua = new WebAssembly.Instance(module, imports).exports;
lua.emscripten_stack_init();
lua.__wasm_call_ctors();
const state = lua.luaL_newstate();
lua.luaL_openlibs(state);
const source = readFileSync(0,"utf8");
// The benchmark harness loads the submission and the tests in separate Lua environments.
// Only this fixed, trusted file may replace the wrapper. Stdin stays data.
const instructions = process.argv[3] === "--instructions";
const wrapper = instructions
  ? readFileSync(new URL("../shared/evaluation/instructions.lua", import.meta.url), "utf8")
  : process.argv[3] === "--math-lua"
  ? readFileSync(new URL("../shared/evaluation/math_lua/worker.lua", import.meta.url), "utf8")
  : `
assert(_VERSION == "Lua 5.4")
local lines = {}
local function emit(...)
  local parts = {}
  for i=1,select('#', ...) do parts[i]=tostring(select(i,...)) end
  lines[#lines+1] = table.concat(parts, "\\t")
  assert(#lines<256)
end
local env = {print=emit}
for name in ("_VERSION assert error ipairs pairs next pcall xpcall select getmetatable setmetatable rawget rawset rawequal rawlen type tonumber tostring math table string utf8 coroutine"):gmatch("%S+") do
  env[name] = _G[name]
end
env._G=env
local fn,err = load(..., "@candidate", "t", env)
if not fn then return "syntax",err end
local ok,msg = pcall(fn)
if not ok then return "error",tostring(msg) end
return "ok",table.concat(lines, "\\n")
`;
function push(s) {
  const bytes = Buffer.from(s);
  const ptr = lua.malloc(bytes.length+1);
  if (!ptr) throw Error("memory limit");
  new Uint8Array(lua.memory.buffer).set(bytes,ptr);
  lua.lua_pushlstring(state,ptr,bytes.length);
  lua.free(ptr);
}
function result(idx) {
  const p = lua.lua_tolstring(state,idx,0);
  if (!p) return "";
  const bytes = Buffer.from(lua.memory.buffer,p);
  return bytes.subarray(0,Math.min(8192,bytes.indexOf(0))).toString();
}
push(wrapper);
if (lua.luaL_loadstring(state,lua.lua_tolstring(state,-1,0))) throw Error(result(-1));
const args = instructions ? JSON.parse(source) : [source];
for (const arg of args) push(arg);
if (lua.lua_pcallk(state,args.length,2,0,0,0)) throw Error(result(-1));
console.log(JSON.stringify([result(-2), result(-1)]));
