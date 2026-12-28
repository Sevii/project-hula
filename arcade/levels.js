// Shared with the Python evaluator. Keep the object below valid JSON.
const levels = {
  "crate": {
    "name": "Crate Escape",
    "rule": "Push C onto X. P is you, # is a wall, . is floor, + is you on X. N up, E right, S down, W left. No pulling. Blocked moves cost a turn.",
    "rounds": [
      {"limit": 5, "board": ["#######","#.....#","#..X..#","#..C..#","#.P...#","#.....#","#######"]},
      {"limit": 11, "board": ["#######","#.....#","#..#..#","#PC.#X#","#.....#","#.....#","#######"]},
      {"limit": 11, "board": ["#######","#.....#","#.....#","#PC.#X#","#..#..#","#.....#","#######"]}
    ]
  },
  "rail": {
    "name": "Switchyard",
    "rule": "Route trains A and B to matching stations. A or B holds that train for one tick. F flips the exit before movement. G changes nothing. Each unheld train moves start -> junction -> selected station. Two trains cannot end a tick at the junction together.",
    "rounds": [
      {"start": [1,0], "exit": "A", "limit": 2},
      {"start": [0,0], "exit": "A", "limit": 3},
      {"start": [0,0], "exit": "B", "limit": 3}
    ]
  },
  "code": {
    "name": "Codebreaker",
    "rule": "Find three distinct digits from 1 to 5. Exact counts correct positions. Misplaced counts correct digits in wrong positions. Pick one unused digit at a time. Each third digit submits a guess.",
    "rounds": [
      {"secret": "124", "clues": ["123","345"], "limit": 1},
      {"secret": "532", "clues": ["123","345"], "limit": 2},
      {"secret": "413", "clues": ["123","345"], "limit": 2}
    ]
  },
  "shell": {
    "name": "Shell Shuffle",
    "rule": "Positions A B C D stay fixed. Each pair swaps the contents of two positions. Apply swaps left to right. Where does the ball finish?",
    "rounds": [
      {"start": "A", "swaps": ["AC","AB","BC"]},
      {"start": "B", "swaps": ["AB","CD","AD","BC","BD","AC","BD","CD"]},
      {"start": "B", "swaps": ["BC","CD","AD","BC","BD","AC","BD","CD"]}
    ]
  },
  "forge": {
    "name": "Number Forge",
    "rule": "Reach the target. A adds 5, B subtracts 3, C doubles, D halves. Stay within 1 to 99 using whole numbers. Invalid operations cost one turn and leave the value unchanged.",
    "rounds": [
      {"start": 4, "target": 18, "limit": 3},
      {"start": 10, "target": 38, "limit": 4},
      {"start": 10, "target": 39, "limit": 4}
    ]
  }
};
