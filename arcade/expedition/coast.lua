-- Walk a straight trail, checking that the return trip still fits.
-- This simple baseline always buys the forecast and never turns a corner.
local function decide(s)
    if s.actions:find("F") then return "F" end
    local dx = {N=0, E=1, S=0, W=-1}
    local dy = {N=-1, E=0, S=1, W=0}
    local function tile(x, y)
        if x < 1 or x > #s.map or not s.map[y] then return "#" end
        return s.map[y]:sub(x, x)
    end
    local function cost(c)
        if c == "~" and s.sky == "storm" then return 3 end
        return 1
    end

    local best, gain = s.actions:sub(1, 1), 0
    local back, home = nil, 0
    if s.x > s.hx then back = "W" elseif s.x < s.hx then back = "E"
    elseif s.y > s.hy then back = "N" elseif s.y < s.hy then back = "S" end
    if back then
        local x, y = s.x, s.y
        while x ~= s.hx or y ~= s.hy do
            x, y = x + dx[back], y + dy[back]
            home = home + cost(tile(x, y))
        end
        best = back
    end

    for d in s.actions:gmatch(".") do
        if not back or (dx[d] == -dx[back] and dy[d] == -dy[back]) then
            local x, y, time, value = s.x, s.y, home, 0
            while time < s.t do
                local prev = tile(x, y)
                x, y = x + dx[d], y + dy[d]
                local c = tile(x, y)
                if c == "#" then break end
                time = time + cost(c) + cost(prev)
                value = value + (tonumber(c) or (c == "?" and 4 or 0))
                if time <= s.t and value > gain then best, gain = d, value end
                if c == "?" then break end
            end
        end
    end
    return best
end
