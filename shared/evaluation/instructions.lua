-- Only the trusted worker loads this file. Each request uses a fresh WASM VM.
-- User code and fixtures are separately compiled text chunks with disjoint globals.
assert(_VERSION == "Lua 5.4")
local mode, source, tests, exports, locals, module, inputs = ...
local function environment()
    local env = {print = function() end}
    for k in ("_VERSION assert error ipairs pairs next pcall xpcall select rawget rawset rawequal rawlen type tonumber tostring setmetatable"):gmatch("%S+") do
        env[k] = _G[k]
    end
    env.getmetatable = function(t)
        if type(t) == "table" then return getmetatable(t) end
    end
    for _, name in ipairs({"table", "string", "math", "utf8", "coroutine"}) do
        env[name] = {}
        for k, v in pairs(_G[name]) do env[name][k] = v end
    end
    env._G = env
    return env
end

local impl, checks = environment(), environment()
if mode == "syntax" then
    local fn, err = load(source, "@candidate", "t", impl)
    if not fn then return "syntax", err end
    return "ok", ""
end

-- Only names from the trusted task contract may cross the chunk boundary.
if locals ~= "" then
    source = source .. "\nreturn {" .. locals:gsub("([%a_][%w_]*)", "%1=%1,") .. "}"
end
local fn, err = load(source, "@implementation", "t", impl)
if not fn then return mode == "test" and "infra_unavailable" or "syntax", err end
local ok, result = pcall(fn)
if not ok then return mode == "test" and "infra_unavailable" or "error", tostring(result) end
for name in exports:gmatch("%S+") do
    if checks[name] ~= nil then return "infra_unavailable", "reserved export " .. name end
    checks[name] = impl[name]
end
if locals ~= "" and type(result) == "table" then
    for name in locals:gmatch("%S+") do
        if checks[name] ~= nil then return "infra_unavailable", "reserved export " .. name end
        checks[name] = result[name]
    end
elseif module ~= "" then
    checks[module] = result
end

-- A few trusted fixtures install a global dependency before calling the entry.
-- Forward only these names, including reassignments. Grader globals stay private.
if inputs and inputs ~= "" then
    local shared = {}
    for name in inputs:gmatch("%S+") do shared[name] = true end
    setmetatable(checks, {
        __newindex = function(t, key, value)
            if shared[key] then impl[key] = value else rawset(t, key, value) end
        end,
        __index = function(_, key)
            if shared[key] then return impl[key] end
        end,
    })
end

if mode == "implementation" then
    local found = false
    for name in (exports .. " " .. locals .. " " .. module):gmatch("%S+") do
        if checks[name] ~= nil then found = true end
    end
    if not found then return "missing_export", "no entry point defined" end
end

local calls, failed = 0, {}
if mode == "test" then
    checks.assert = function(value, ...)
        calls = calls + 1
        if not value then error(failed, 0) end
        return value, ...
    end
end
local check, parse_error = load(tests, "@tests", "t", checks)
if not check then return mode == "test" and "syntax" or "infra_unavailable", parse_error end
local passed, reason = pcall(check)
if not passed then
    if rawequal(reason, failed) then return "assertion", "assertion failed" end
    return "error", tostring(reason)
end
if mode == "test" and calls == 0 then return "no_assertions", "no assertions executed" end
-- The maze host supplies a trusted observation call. Never parse candidate stdout.
if mode == "maze" then
    if type(reason) ~= "string" or not reason:match("^[NESW]$") then
        return "invalid_action", ""
    end
    return "ok", reason
end
return "ok", ""
