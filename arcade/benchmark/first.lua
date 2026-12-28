-- Minimal deterministic control. The observation contains s.text and s.actions.
local function decide(s)
    return s.actions:sub(1, 1)
end
