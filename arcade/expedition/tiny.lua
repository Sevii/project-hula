-- The default tiny island. Buy the forecast, then take the dry trail or ford.
local function decide(s)
    if s.actions:find("F") then return "F" end
    if s.sky == "sun" then
        if s.loot == 0 then return "E" end
        return "W"
    end
    if s.y == 1 or s.S == "?" then return "S" end
    return "N"
end
