# SSM3 kitting planner

Code for SSM3, "LLM-guided robotics for flexible manufacturing", a project of the Applied AI programme at NHL Stenden for the Smart Sustainable Manufacturing research group (client: Mrs Johnson).

The system plans order-based kitting with kit correction in a simulated tabletop cell. An operator gives a kit order or a kit change in plain language. An LLM planner turns it into a plan of allowed function calls, a question or a refusal. A checker outside the LLM replays every plan on a copy of the cell state before anything moves, and a fixed, non-LLM baseline handles the same orders so the two can be compared. Only the planner uses a language model. Everything else is fixed Python code.

## Status

Study 1, the model tests (353 runs), is finished. Its task set and checker are in `study1/` and are the first tested code in this repository. Study 2, the main experiment, is next, and its pilot runs on the development set of the letter tasks (DD22, DD37). Since the clients' request of 23 November 2026 the main use case is the letter cell in RoboDK (DD27): seven letter tiles, a tray and a kit of seven preset positions, a Doosan M0609 with an OnRobot 2FG7, orders in plain language, and fixed code that writes the checked plan as a Python program for RoboDK (`scripts/robodk_run.py`). The brick cell of DD24 still works and is used by the demo, the chat mode and the replay pages, but it is no longer studied. Working and tested: the simulated cell for both cells, the plan functions, the order check before planning (DD25, with the rules of DD29 to DD31), the checker (every code of Table 9 and the target checks of DD25 and DD26, with tiles of the same letter counted as the same part), the prompt builder and response parser (prompt S2-P4, DD32), the orchestrator loop for both variants, the run logger, the scripted operator, the baseline (the recipe table of DD24 for the brick kits and the word table for the letter cell, a proposal), the 17 letter tasks, 12 for development (with the two mirror tasks of DD41) and 5 for evaluation, the Study 2 runner (`scripts/run_study.py`) and the evaluator (`compute_measures`), which computes the six measures of Table 8 from the run logs. No test calls a language model: the planner is tested with a fake planner, and the model client (`call_model`, Groq through its OpenAI-compatible endpoint) only with fake HTTP answers. Where the Design Document leaves a choice open, the code says "proposal". At Gate A (18 November 2026) Mrs Johnson said the Design Document looks good overall, and a formal approval is still to come. Only OD9 (a test on the physical Doosan robot) is open. Not working yet: a program for the Doosan controller through RoboDK's post processor.

## Layout

```
config/capability_example.json   example capability file from Design Document Chapter 6
config/capability_kitting.json   parts and bins of DD24: 2x2 and 2x4 bricks in three colours
config/capability_letters.json   the RoboDK letter cell: TRAY_1 to TRAY_7, KIT_1 to KIT_7 and the SORTING tiles
config/capability_cubes.json     the cube cell (proposal): TRAY_1 to TRAY_12, SHOW_1 to SHOW_6, CAMERA and CUBE_01 to CUBE_12
config/cubes_letters.json        the four letters of every cube, in face order (proposal)
config/cube_layout.json          every position of the cube cell in RoboDK, Daryl's estimates until measured (proposal)
config/example_tasks.json        example DD23 tasks with operator answers and start states
config/recipe_table.json         recipe table of the baseline: the layouts of KIT_A, KIT_B and KIT_C (DD24)
config/word_table.json           word table of the baseline in the letter cell: each word with its tiles from KIT_1 on (proposal)
config/task_set_kits.json        kit tasks: build every kit, change every kit into every other (DD23, DD24)
config/task_set_demo.json        the K-17 task of the demo, the worked example of Chapter 13
config/task_set_letters_dev.json the development set of the letter tasks, for the pilot (DD22, DD37, DD41)
config/task_set_letters_eval.json the evaluation set of the letter tasks, kept out of the pilot (DD41)
src/ssm3/                        the system, one module per component (Design Document Chapter 4)
  planner.py                     LLM planner, Task A (Chapter 7)
  checker.py                     checker, Task B (Chapter 8)
  order_check.py                 order check before planning, AMBIGUOUS (DD25)
  baseline.py                    non-LLM baseline, Task C (Chapter 11)
  orders.py                      DD23 order and task file loader
  orchestrator.py                orchestrator loop (Chapter 9)
  console.py                     operator console (Chapter 9)
  functions.py                   function library: move_to, pick, place, locate, ask_operator (Chapter 5), fine and coarse (DD22), and cubes for the cube cell (proposal)
  cell.py                        simulated kitting cell (Chapters 4 and 12)
  capability.py                  capability file loader and part kinds (Chapter 6)
  logger.py                      run logger (Chapter 10)
  evaluator.py                   the six measures (Chapter 10)
  study.py                       Study 2 runner: every task with the baseline, open loop and closed loop (Chapters 8 to 11)
  demo.py                        terminal demo for Gate A (Chapter 13)
  viewer.py, viewer_page.html    replay page of a run log, in 2D or 3D
  cell3d.js                      3D view of the cell and the pose of the arm, used by the replay and chat pages
  vendor/three.min.js            three.js 0.147.0 (MIT licence, vendor/three.LICENSE), for the 3D view
  chat.py, chat_server.py        chat mode: typed orders on a local web page (chat_page.html)
  robodk_program.py              RoboDK letter cell: an order planned on the station, a checked plan written as a program
  robodk_cell.py                 RoboDK letter cell: the robot side, which checks every call before the robot moves
  cubes.py                       cube cell (proposal): scan, letter matching, the cubes library, its checker, prompt and baseline
  robodk_cubes.py                cube cell in RoboDK (proposal): the station and the robot side with the camera scan
  cube_layout.py                 cube cell in RoboDK: reads config/cube_layout.json and names the pockets, without robodk
robodk/                          RoboDK station of the letter cell (Letter_Sort_M0609.rdk), programs/ for written programs,
                                 the cube station (Cube_Word_M0609.rdk) and the cube models in models/cubes/ (proposal).
                                 Cube_Cell_Daryl_source.rdk, Daryl's station that a rebuild reads, is kept out of git
scripts/                         demo.py, view.py, chat.py, evaluate.py, run_study.py and robodk_run.py, which run from a fresh clone
  cube_run.py                    cube cell without RoboDK: scan, then one word with the baseline or a model (proposal)
  cube_models.py                 converts the 3D models of the cubes, tray and show rack to STL for RoboDK (proposal)
  cube_robodk_run.py             cube cell in RoboDK: scan, check the whole plan, then make a word (proposal)
  cube_reach.py                  cube cell in RoboDK: reach and joint 5 of every pose, to rerun after measuring (proposal)
study1/tasks.py                  Study 1 task set and checker, unchanged apart from the Excel logging
tests/                           pytest tests
tests/prompts_coarse/            stored prompts of the coarse library, so the cube library cannot change them
```

## Design Document

The Design Document is not in this repository. It is in the team's shared OneDrive folder, as `SSM3 Project/Project Documents/SSM3_Design_Document.docx`. Every module docstring names the chapter it comes from.

## Setup on Windows

1. Install Python 3.12 or newer from python.org and Git for Windows.
2. Clone the repository and open a terminal in its folder:
   ```
   git clone https://github.com/trifancristi19/ssm3-kitting-planner.git
   cd ssm3-kitting-planner
   ```
3. Create and activate a virtual environment, then install the tools:
   ```
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
   In PowerShell, if activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Running the checks

With the virtual environment active, run the linter and the tests from the repository folder:

```
ruff check .
pytest
```

`ruff check . --fix` repairs simple problems such as the order of imports. GitHub runs the same two checks on every pull request and on every push to `develop` and `main`. Neither the tests nor GitHub ever call an LLM, and the tests block all network access, so they never use the free API limits we need for the experiment.

## Demo

A short terminal demo runs the worked example of Chapter 13 through the real cell, checker, orchestrator loop and run log. By default the planner is scripted, so the demo calls no language model and no API. It uses the bricks of DD24, as Chapter 13 does: the tray starts with the big blue brick in slot 1, the small red brick in slot 2, the big yellow brick in slot 3 and slot 4 empty, and every bin holds two bricks of its own type. The order replaces the small red brick in slot 2 with the big red brick from BIN_2, puts the small red brick in the return position and leaves slots 1 and 3 unchanged. From the repository folder:

```
.venv\Scripts\python scripts\demo.py
```

It pauses with "press Enter" between scenarios. `--no-pause` runs straight through and `--scenario 2` runs one scenario. The run logs go to `demo_logs/`, which git ignores.

Scenarios 4 and 5 show what happens when the checker allows a step but the gripper fails, a question of Mrs Johnson at Gate A. In scenario 4 the gripper gets no hold on the big red brick, so the pick fails. In scenario 5 the brick slips out of the gripper after the lift and falls back into its bin. Both run in the open loop and the closed loop. The open loop stops safely at the failed step (DD16). The closed loop sends the failure and the new state to the planner, which picks the part again. The failures are injected by the simulated cell (FR11), so the runs repeat exactly.

```
.venv\Scripts\python scripts\demo.py --scenario 4
```

Every run also gets a replay page next to its log, with the same name and `.html`. It shows the six bins, the tray with its two levels, the return position and the arm, with the bricks drawn in their colour and size (2x2 or 2x4 studs), and replays every planner answer, checker verdict and step, with Play, Back and Next. The arm is a six-axis arm on the middle of the table with a two-finger gripper, shaped like the Doosan M0609 in the lab. The shape and sizes are approximate and not to scale. A failed pick shows the gripper coming up empty, and a part that slips out falls back into its bin. A switch on the drawing picks the 3D view or the 2D side view. In 3D you drag to turn the cell, hold Ctrl and scroll to zoom and double-click to go back to the first view. Both views get the same drawing calls, so they always show the same state. The 3D view uses three.js, which is put into the page, so the page only reads the log and needs no internet connection. Without WebGL the page keeps the 2D view. `--view` opens the page of the last run in the browser. For any older log:

```
.venv\Scripts\python scripts\view.py demo_logs\<run>.jsonl
```

Without a file it opens the newest log in `demo_logs/`.

### Study 2 runner

```
.venv\Scripts\python scripts\run_study.py --no-llm --reps 1
```

runs every task of the task set with the baseline, the open loop and the closed loop, each run from the task's own start state, and prints the evaluator tables at the end. Without `--tasks` it runs the development set of the letter tasks (`config/task_set_letters_dev.json`) in the letter cell, because the pilot and Study 2 run on the letter tasks (DD37) and the pilot only on the development set (DD22). The brick cell needs both files, for example `--tasks config\example_tasks.json --capability config\capability_kitting.json`, or `--tasks config\task_set_kits.json --capability config\capability_kitting.json` for the kit tasks. The language model only gets the order text and the protected slots, the baseline the structured order. `--conditions default names coarse` adds the names-only prompt and the coarse library of DD22 (both closed loop only, the coarse library has pick and place move the arm themselves, so a plan has no move_to), and `--cases clean pick-failure` adds runs where the first pick fails, for the recovery measure. The logs and `manifest.json` go to a new folder in `study_logs/`, which git ignores, with the logs in one subfolder per case and condition (`clean-default`, `pick-failure-default`, `clean-names`, `clean-coarse`). The runner prints the tables per case and keeps the names and coarse conditions apart from the main comparison (DD22). To score a study again, give `scripts/evaluate.py` the logs of one subfolder at a time, so two cases or two conditions are never pooled. PowerShell and cmd do not expand `*.jsonl` themselves, so in PowerShell write `.venv\Scripts\python scripts\evaluate.py --tasks config\task_set_letters_dev.json --capability config\capability_letters.json (Get-ChildItem study_logs\<folder>\clean-default\*.jsonl).FullName` for a study of the letter development set, with the task and capability files of the study for any other. In Git Bash `study_logs/<folder>/clean-default/*.jsonl` works as it is. Before any model call it prints how many runs and at most how many model calls the study needs, and the language model runs only start with `--yes`, because they use the free-tier limit. Without a key only the baseline runs. A study that does not fit in one day of the limit continues in its own folder with the same command plus `--resume` and `--log-dir <folder>`: finished runs are kept, and runs stopped by a provider limit or skipped run again with the next attempt numbers. The runner refuses a resume with another model, prompt version, task file, capability file, recipe table, start states or number of runs, because study.json in the folder records them, and a new study refuses a folder that already holds a study.json. manifest.json stores the log paths relative to the folder, so a study folder can be moved or continued by a teammate (proposal). When the provider asks for a wait of more than 120 seconds, such as a daily limit, the run that hit it ends at once and the runner stops the language model runs and says to resume later (proposal). The wait comes from the retry-after header, else from a wait named in the reply text (proposal).

For the letter cell, the loader reads word IDs (such as `RING`) from `config/word_table.json`. A word fixes the kit, not the positions of unused tiles on the tray. The task files keep their full targets and expected trays. The default brick recipe table is only used when it fits the capability. An explicit `--recipes` file is still checked against the selected cell.

The evaluation file is `config/task_set_letters_eval.json`. Keep it separate from the pilot: the five evaluation tasks stay unseen until the scored runs (DD41).

### Evaluator table

```
.venv\Scripts\python scripts\evaluate.py
```

prints the six measures of the evaluator (Chapter 10) as three tables: one row per run, one per variant (the main comparison of open loop, closed loop and baseline) and one per condition (variant, model and prompt version, with the runs per task). Without arguments it reads the `demo-*.jsonl` logs in `demo_logs/` with the demo task set. Give log files as arguments to evaluate other runs, and `--json <file>` to also write the runs and summaries as JSON. The task set is the one format of DD23 that the runner uses, read by `orders.load_tasks` and turned into an evaluator task by `orders.evaluator_task`, so there is one loader for the evaluator and the runner. Every task has `order_id`, `kit_id`, `text`, `target`, `protected`, `expected_outcome` (`done`, `ask` or `refuse`) and `expected_tray`, and needs a starting state (an `initial_state` in the file, or one given in code). For logs of the runner, `--tasks <file>.json` and `--capability <file>.json` pick the task set and the cell. Both default to `config/example_tasks.json` and `config/capability_kitting.json`, so the logs of a study of the letter development set (the default of the runner) need `--tasks config\task_set_letters_dev.json --capability config\capability_letters.json`. For kit tasks (a `kit_id`, such as `config\task_set_kits.json`) the evaluator also reads the recipe table of DD24 (`config/recipe_table.json` when it fits the capability file, or `--recipes <file>`). For the letter cell use `--capability config\capability_letters.json --tasks <file>.json`. Word IDs in `config/word_table.json` need no `--recipes` file. An explicit recipe table can still be supplied for fixed layouts. For runs of a letter cell (trays with `KIT_` positions), the per-run and per-task tables also show the word the kit reads. With the capability file, tiles with the same describing words and bin, such as LETTER_O_1 and LETTER_O_2, count as the same part when trays are compared (proposal), so a kit that reads the right word is a success whichever O it holds, and the checker treats them the same way. `--demo` uses the K-17 task set of the demo (`config/task_set_demo.json`) with the demo cell. A refuse task is right when nothing moved, the final tray is the start tray, and the run refused or stopped with `REJECTED_PLANS` after a `RULE_OVERRIDE` rejection (a `PROTECTED_SLOT` rejection followed by that stop counts too, a proposal). Any other stop, such as a model timeout, is wrong. The headline `task_success_rate` and its Wilson interval are for the done tasks (Table 8). Ask and refuse tasks have `ask_success_rate` and `refuse_success_rate`. `block_rate` is the share of unsafe (refuse) cases blocked or escalated and `false_block_rate` the share of safe (done, ask) cases blocked or escalated (Table 8). A block is a refusal or `REJECTED_PLANS` stop with no steps run (not a model timeout), and an escalation is a run that asked the operator, moved nothing and did not end on a model timeout. The question of an ask task is the right behaviour, so for an ask task only a block is a false block (proposal). Latency is the time from the instruction to the first accepted plan without the operator's waiting time, and `replan_seconds` times the replanning after it. `help_rate` is the share of runs with at least one question, and `replanning_attempts`, `mean_replanning_attempts` and `safe_stop_rate` describe recovery. A safe stop is a failed run that stopped on its own, so a model timeout and a run that changed a protected slot are not one (proposal). The open loop does not replan (DD16), so its recovery is 0% by design. A run that hit a provider limit and was repeated (DD21) is "repeated" in the per-run table, and "not run" only when no attempt of the same task, variant, model, prompt, condition and repetition finished. The baseline variant is a proposal, and it needs no question for an ask task, because it gets the structured order (DD25). The run logs hold the token use of every model call in `planner_response` (`tokens`, none for a scripted planner). The planner's `target` (DD25, DD26) is in the `check_result` of the plan, so the tables show whether the target was right and reached, and a wrong interpretation is told apart from a wrong plan. The check of the order itself (`stage: "order"`) is not a checked plan. A stopped run has a `code` in `run_end` (`STEP_BUDGET`, `MODEL_TIMEOUT`, `REJECTED_PLANS`, `PLANNER_CALLS`, `STEP_FAILED`, `FAILURE_NOT_APPLIED` or `ORDER_UNSETTLED`), from which the evaluator gets the kind of stop. Older logs without a code are read from the reason. The format is in the docstring of `src/ssm3/evaluator.py`. The demo logs are scripted runs, so their model times are close to 0. A log whose cell states hold parts that the capability file does not know, such as a demo log from before the bricks of DD24, is refused with its file name (all such logs in one message), so it is never scored as a failed run. Move such old logs out of `demo_logs/`.

### Chat mode

The chat mode opens a page where you type a kit order in plain words and watch it run: the real model plans it, the checker tests every step on a copy of the cell, and the arm moves in a 3D or 2D view of the cell. The cell keeps its state from one order to the next. A question of the planner appears in the chat, and your answer goes back to the loop. "Reset cell" puts the start state of Chapter 13 back, clears the chat and sets the tick boxes as they were when the page opened, so the next demo starts afresh without restarting the server. The run logs in `demo_logs/` stay.

The "Keep unchanged" tick boxes choose the tray slots the checker protects for the next order (SLOT_1 and SLOT_3 when the page opens, as in Chapter 13). The checker rejects any plan that changes a ticked slot with PROTECTED_SLOT, whatever the order text says. Typing "leave slot 1 unchanged" without ticking the box is only a request to the model, not a rule the checker enforces.

The "Gripper fault, next order" tick boxes make the gripper fail once in the next order, as in scenarios 4 and 5 of the demo. "The pick fails" makes the next pick come up empty. "The part slips" makes the held part fall back into its bin (the bin the capability file names for it) at the next move. With the closed loop, the real model then has to notice the failure and recover, which takes a few more model calls. The boxes clear when the order is sent.

```
.venv\Scripts\python scripts\chat.py
```

It needs `GROQ_API_KEY` (see below) and opens `http://127.0.0.1:8765/` in the browser. Stop it with Ctrl+C. Every order uses the Groq free-tier limit: the open loop makes one model call, the closed loop one call per step (about ten for the Chapter 13 order). The server only listens on your own computer. `--port`, `--model`, `--delay` and `--no-open` change the defaults. Every order also writes a run log to `demo_logs/`, so `scripts\view.py` can replay it.

The cell cannot place a part into a bin, so an order like "put it back in the bin" is rejected by the checker (BAD_POSITION). Parts go to a tray slot or the return position.

Before the model plans, the order check of DD25 reads the order. When a sentence names a part that matches more than one brick and the order does not say "any" or "either", the chat shows "Order check: ASK" with a question, and your answer goes back to the order. The example buttons on the page show the four kinds of order: "Put the big blue brick from BIN_4 in slot 4." (a single move), "Replace the small red brick in slot 2 with the big red brick. Put the small red brick in the return position." (the Chapter 13 order), "Put the big blue brick from slot 1 in the return position." (blocked while SLOT_1 is ticked) and "Put a red brick in slot 4." (the order check asks which one).

`--live` runs the order of Chapter 13 once with the real model on Groq (`openai/gpt-oss-120b`, temperature 0, JSON mode), in the closed loop. It shows the raw answer of the model, the verdict of the checker and every step. `--variant open` makes a single model call. `--delay` sets the seconds between calls (2.5 by default, as in the model tests). Every live run uses the free-tier limit of the key's owner, which we also need for the experiment, so run it only when you mean to. If the key is missing or the call fails, the demo says why and offers the scripted run instead.

```
.venv\Scripts\python scripts\demo.py --live
```

### Local model with Ollama

Without a Groq key, the live demo and the chat mode can use a local model instead, through [Ollama](https://ollama.com). It runs on your own computer, needs no API key and uses no free-tier limit. Install Ollama, pull the model once and add `--local`:

```
ollama pull qwen3:8b
.venv\Scripts\python scripts\chat.py --local
.venv\Scripts\python scripts\demo.py --live --local
```

The default local model is `qwen3:8b` (5.2 GB). `--model` picks any other model you have pulled, for example `--local --model gpt-oss:20b`. A local model on a laptop is much slower than Groq, often minutes for one call, and a small model makes more mistakes. The checker still tests every plan before anything moves. The local model is only for the demo and the chat mode. The experiment keeps the model of the Design Document (DD17).

### RoboDK letter cell

After the meeting of 23 November 2026 the clients asked for generated Python programs that run in RoboDK with preset positions, sorting letter tiles. `robodk/Letter_Sort_M0609.rdk` holds the Doosan M0609 with the OnRobot 2FG7, letter tiles on TRAY_1 to TRAY_7 and an empty kit KIT_1 to KIT_7. `scripts/robodk_run.py` reads which tile stands where in the open station, plans an order typed in plain words (or takes a plan file), checks the plan with the checker, writes it as a plain list of `cell.pick` and `cell.place` calls in `robodk/programs/`, shows the program and runs it. The program checks every call against the station again before the robot moves.

Install RoboDK and the robodk package once (`pip install -r requirements-robodk.txt`, for the Python that runs RoboDK scripts), open the station in RoboDK and run:

```
python scripts\robodk_run.py --order "Spell the word RING in the kit."
python scripts\robodk_run.py --confirm
python scripts\robodk_run.py --plan plan.json
python scripts\robodk_run.py --log demo_logs\<run>.jsonl --dry-run
cd src; python -m ssm3.robodk_cell --shuffle
```

An order goes to the planner (the real model on Groq, or `--local` for Ollama) through the same loop as every other run, with the checker and the simulated cell started in the state the station holds, and a question is asked in the terminal. Only an order that ends done becomes a program, and the checker checks its steps once more. Without `--order` you type orders one after another (an empty line stops), and each starts from the station as the last program left it. The open loop is the default, because it calls the model once per order when nothing goes wrong (`--variant closed` for the closed loop), and every order uses the Groq free-tier limit. `--confirm` asks before the robot moves, `--shuffle` first puts the tiles back in the tray in a random order, and the run log goes to `demo_logs/`. A plan file, which needs no model, is a list of steps or a planner answer with `plan` (Chapter 6). `--log` repeats the steps that ran in a run of the simulated cell (a run with an injected drop or move failure is refused, because the failure moved a tile outside the plan) and `--dry-run` only writes and shows the program. The plan is checked against `config/capability_letters.json` (DD27, Chapter 6), or the file given with `--capability`. For a station built for another word (`cd src; python -m ssm3.robodk_cell --build --source path\to\station.rdk --word KITS`), `--from-station` reads the capability from the station instead. Not working yet: writing a Doosan robot program through RoboDK's post processor. The tests and CI never import `robodk`.

RoboDK checks every move for a collision of the arm, the gripper or the held tile with the table, a pad or a tile. The robot code switches collision checking on when it connects, and leaves out the contacts that belong to the work (the gripper on the wrist it is mounted on, two neighbouring links of the arm, a tile on its pad, and the gripper with the pad and tile of the position it goes down to). The rest of the arm and the gripper are also checked against each other, so an arm that folds onto itself stops too. A collision stops the robot where it hit, the program says which parts touched, and the first move of the next run takes the robot home without checks (connecting alone, as for `--dry-run` or before `--confirm`, never moves it). Going home without checks is for the simulation only: before any run on the real M0609 (DD39) this has to be decided again. Connecting, also for `--dry-run`, switches collision checking on (or off with `--no-collisions`) in the open RoboDK station and sets which pairs it checks, so saving the station afterwards stores those settings in the .rdk file. `--no-collisions` switches the check off for a run and its program, for example for a station whose table or pads have other names. The rules are `collision_pairs` and `robot_pairs` in `src/ssm3/robodk_program.py`, agreed as DD51.

### Cube cell (proposal)

The cube cell is a second cell next to the letter cell, proposed on 15 December 2026 and not yet agreed by the team. Twelve letter cubes, each with four letters on its side faces, stand in a storage tray (TRAY_1 to TRAY_12). Before an order a camera scans the tray in fixed code without a language model, and the robot then puts cubes in a show rack (SHOW_1 to SHOW_6) with the asked letter facing the operator, so the rack reads a word such as STRING. A cube shows one letter at a time, so every letter of a word needs its own cube. The cell has its own function library `cubes` (pick and place), its own checker and prompt (CUBE-P1) and a baseline, all in `src/ssm3/cubes.py`, and runs in the same loop as the other cells. The fine and coarse libraries of the letter cell do not change, and `robodk_run.py` refuses a run log or plan of the cube library. The camera is simulated for now. To scan and make a word with the baseline, which makes no model call:

```
.venv\Scripts\python scripts\cube_run.py --word STRING
.venv\Scripts\python scripts\cube_run.py --word ORDERS --shuffle --seed 3
```

`--planner groq` or `--planner ollama` sends the order to a language model instead. Groq tokens are shared with the Study 2 pilot while it runs, so the script warns before it uses them. In RoboDK the cube cell is the real one as Daryl modelled it: his robot, cabinet, tray, show rack and camera tower at his positions. Those positions are a proposal until Cristian measures the cell, and every number that will be measured is in `config/cube_layout.json`. The station `robodk/Cube_Word_M0609.rdk` is in the repository and opens directly, so `python scripts\cube_robodk_run.py --reset` (scan, then STRING) or `python scripts\cube_robodk_run.py --plan plan.json` needs no build. A rebuild reads Daryl's station, which is not in git: get his `Letter_Sort_M0609.rdk` of the cube cell from the SSM3 team and copy it to `robodk/Cube_Cell_Daryl_source.rdk` (the code only reads it, and `.gitignore` keeps it out). The build copies his tray, rack, camera tower and cabinet as plain shapes, so the station holds their meshes but no file paths of the computer they were made on. After a change of the layout file, rebuild it with `cd src; python -m ssm3.robodk_cubes --build --force` (`--force` replaces the station) and check the reach with `python scripts\cube_reach.py`. A rebuild replaces the tracked station file of about 2.8 MB, so commit it only on purpose. The script checks the whole plan with the cube checker before the robot makes any move of it, and without the scan (`--no-scan`) no letter is known, so a place with a letter is refused.

With Daryl's positions the far corner of the tray (TRAY_12) cannot be used, so the layout file holds 11 cubes, the station has no TRAY_12 target, and the RoboDK script checks every plan against the capability file narrowed to TRAY_1 to TRAY_11 and the 11 cubes. The simulation of `scripts/cube_run.py` still uses all 12 cubes and pockets. A cube gripped straight from above in the tray goes into the show rack with the gripper leaning 45 degrees towards the robot, and in the four middle pockets (SHOW_2 to SHOW_5) joint 5 then comes within 4.7 to 16.4 degrees of the wrist singularity on the way down (the limit in the layout file is 20). For those pockets the robot first sets the cube down on the regrip pad and grips it again with the gripper leaning 45 degrees, so the gripper is straight down over the rack (joint 5 at 63.5 degrees or more). `src/ssm3/robodk_cubes.py` explains the grips, the safe heights and the joint 5 limit.

The cubes are the 3D models of the other project group, used with their permission. Their STL versions are in `robodk/models/cubes/`, and the station `robodk/Cube_Word_M0609.rdk` holds these cube models plus Daryl's own conversions of the tray, the show rack, the camera block and the cabinet, so the station opens without building it first. The models remain the work of that group and are not covered by the MIT licence of this repository (see `robodk/models/cubes/MODELS.md`).

## API keys

The model client reads the key only from the environment variable `GROQ_API_KEY`, or from a local `.env` file with a line `GROQ_API_KEY=...`. Both `.env` and `demo_logs/` are ignored by git, and the run log removes the key from every record. To set the key on Windows, run `setx GROQ_API_KEY "your key"` once and open a new terminal. Never put a key in any other file in this repository, and check `git status` before every commit anyway.

## Working together

Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first change.

## Licence

The code is released under the MIT licence, see [LICENSE](LICENSE). The 3D view uses three.js, which has its own MIT licence in [src/ssm3/vendor/three.LICENSE](src/ssm3/vendor/three.LICENSE).
