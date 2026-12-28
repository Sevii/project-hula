-- Perfect report baseline for Scout's Fee level 1. Probabilities are fractions.
local function decide(s)
    if s.known ~= "" then return s.known end
    local n, d = s.red:match("(%d+)/(%d+)")
    local p = tonumber(n) / tonumber(d)
    if s.actions:find("S") and s.prize * math.min(p, 1 - p) > s.fee then
        return "S"
    end
    if p >= 0.5 then return "R" end
    return "B"
end
