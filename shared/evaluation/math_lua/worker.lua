-- Runs only in the pinned WASM instance or disposable Lua container.
-- The input is a length-prefixed LuaUnit module, candidate and translated tests.
local payload = ...
local size, length, entry, count, pos = payload:match("^(%d+) (%d+) ([%a_][%w_]*) (%d+)\n()")
size, length, count = tonumber(size), tonumber(length), tonumber(count)
local module = payload:sub(pos, pos + size - 1)
local source = payload:sub(pos + size, pos + size + length - 1)
local tests = payload:sub(pos + size + length)

-- LuaUnit 3.4 requires math and initializes its own clock and exit handler.
-- Use its actual comparison functions without process access or CLI discovery.
local lib = {
    os = {clock = function() return 0 end},
    require = function(name) assert(name == "math"); return math end,
}
lib._G = lib
setmetatable(lib, {__index = _G})
local unit = assert(load(module, "@luaunit", "t", lib))()
assert(unit.VERSION == "3.4")

local env = {print = function() end}
for name in ("_VERSION assert error ipairs pairs next pcall xpcall select rawget rawset rawequal rawlen type tonumber tostring"):gmatch("%S+") do
    env[name] = _G[name]
end
for _, name in ipairs({"table", "string", "math", "utf8", "coroutine"}) do
    env[name] = {}
    for k, v in pairs(_G[name]) do env[name][k] = v end
end
env._G = env
-- Return the local entry point across a chunk boundary. The candidate can
-- neither see nor shadow grader locals, assertions, or the test environment.
local chunk = load(source .. "\nreturn " .. entry, "@candidate", "t", env)
if not chunk then return "syntax", "0" end
local ok, fn = pcall(chunk)
if not ok or type(fn) ~= "function" then return "runtime", "0" end

local passed, ran, finished = 0, false, false
local failed = {}
local test_env = {[entry] = fn}
local api = {
    assertEquals = function(actual, expected)
        if not pcall(unit.assertEquals, actual, expected) then error(failed, 0) end
        passed = passed + 1
    end,
    LuaUnit = {run = function()
        assert(not ran)
        ran = true
        test_env.test_humaneval()
        return 0
    end},
}
test_env.require = function(name) assert(name == "luaunit"); return api end
test_env.os = {exit = function(code) finished = code == 0 end}
local check = assert(load(tests, "@tests", "t", test_env))
local success, err = pcall(check)
if not success then
    return (err == failed and "assertion" or "runtime"), tostring(passed)
end
if not ran or not finished or passed ~= count then return "unavailable", tostring(passed) end
return "pass", tostring(passed)
