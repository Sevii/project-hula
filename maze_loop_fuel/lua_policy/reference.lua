-- Written reference policy. Only reads the same observations as the player.
local function decide(h, gx, gy)
  local p = h[#h]
  if gx == p.x then
    if gy < p.y and p.y - gy <= p.N then return "N" end
    if gy > p.y and gy - p.y <= p.S then return "S" end
  elseif gy == p.y then
    if gx < p.x and p.x - gx <= p.W then return "W" end
    if gx > p.x and gx - p.x <= p.E then return "E" end
  end

  local function key(x,y) return x .. "," .. y end
  local visited = {}
  for _,row in ipairs(h) do visited[key(row.x,row.y)] = row end

  -- Search through known cells. Carry the initial move along each path.
  local dirs = {{"N",0,-1},{"E",1,0},{"S",0,1},{"W",-1,0}}
  local queue = {{cell=p}}
  local seen = {[key(p.x,p.y)]=true}
  local head = 1
  while head <= #queue do
    local entry = queue[head]
    head = head + 1
    local cell = entry.cell
    for _,v in ipairs(dirs) do
      local d = v[1]
      if cell[d] > 0 then
        local id = key(cell.x+v[2],cell.y+v[3])
        local first = entry.first or d
        if not visited[id] then return first end
        if not seen[id] then
          seen[id] = true
          queue[#queue+1] = {cell=visited[id],first=first}
        end
      end
    end
  end
end
