# Adding NVIDIA Alpamayo 2 Edge (replay mode)

Alpamayo only runs on **Linux with Python 3.12** and needs almost the whole 8 GB GPU, so it cannot run next to CARLA.
We therefore **record** a snowy drive in CARLA first, then run Alpamayo on the recording in **WSL**, then build a video.

```
Windows + CARLA            WSL (Ubuntu) + Alpamayo           Windows
alpamayo.record    ──►     run_alpamayo.py           ──►     alpamayo.make_video
(images + poses)           (planned paths)                    (comparison video)
```

## One-time setup (on the RTX 5060 laptop)

1. **Hugging Face access** (do this yourself in the browser):
   - Log in at <https://huggingface.co>, open <https://huggingface.co/nvidia/Alpamayo2-Edge> and accept the terms if asked.
   - Create a **read** access token under Settings → Access Tokens.
2. **WSL with Ubuntu.** In PowerShell, check whether it exists: `wsl -l -v`. If not, install it (admin PowerShell, then reboot):
   ```
   wsl --install -d Ubuntu-24.04
   ```
   In Ubuntu, `nvidia-smi` must show the RTX 5060 (the Windows NVIDIA driver provides the GPU to WSL automatically).
3. **Alpamayo code** (in Ubuntu):
   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source ~/.bashrc
   git clone https://github.com/NVlabs/alpamayo2-edge ~/alpamayo2-edge
   cd ~/alpamayo2-edge
   export UV_PROJECT_ENVIRONMENT=.venv
   uv sync --locked --dev
   source .venv/bin/activate
   hf auth login          # paste your token
   ```

## Every run

1. **Record** (Windows, CARLA running, from `C:\Pulsemo\snowdrive`), about 60 s of simulated driving:
   ```
   C:\Pulsemo\snowdrive-env\Scripts\python -m alpamayo.record --model models\snow --out C:\Pulsemo\alpamayo_rec
   ```
2. **Close CARLA**, then in Ubuntu test **one** query first:
   ```
   cd ~/alpamayo2-edge && source .venv/bin/activate
   python /mnt/c/Pulsemo/snowdrive/alpamayo/run_alpamayo.py --rec /mnt/c/Pulsemo/alpamayo_rec --limit 1
   ```
   Check: no "out of memory" error, the printed path goes **forward** (tens of metres), and the time per query.
   Then run all queries (safe to stop and resume; `--every 2` halves the work):
   ```
   python /mnt/c/Pulsemo/snowdrive/alpamayo/run_alpamayo.py --rec /mnt/c/Pulsemo/alpamayo_rec
   ```
3. **Video** (Windows):
   ```
   C:\Pulsemo\snowdrive-env\Scripts\python -m alpamayo.make_video --rec C:\Pulsemo\alpamayo_rec --out demo_alpamayo.mp4
   ```
   Add `--show-reasoning` to print Alpamayo's reasoning text on the video.

## If it runs out of GPU memory
Close every other GPU program (CARLA, browsers with video). If it still fails, use a rented cloud GPU with ≥ 16 GB
for step 2 only: copy `C:\Pulsemo\alpamayo_rec` there, run the same commands, copy `alpamayo_results.json` back.
