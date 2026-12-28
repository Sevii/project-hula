-- Only export fixture reads and pure helpers to the Lua program.
local names = {}
for line in io.lines("/work/.inventory") do names[line] = true end
local function read(path)
    assert(names[path], "unknown file")
    local f = assert(io.open(path, "r"))
    local data = f:read("a")
    f:close()
    return data
end
local function ls()
    local out = {}
    for name in pairs(names) do out[#out+1] = name end
    table.sort(out)
    return out
end
local env = {read=read, ls=ls, math=math, string=string, table=table, print=print,
    tonumber=tonumber, tostring=tostring, pairs=pairs, ipairs=ipairs, type=type,
    assert=assert, select=select, next=next}
local fn = assert(load(io.read("a"), "action", "t", env))
local result = fn()
if result ~= nil then print(result) end
