@echo off
echo Close browsers (Edge/Brave) and heavy apps first for maximum free RAM!
echo Running Qwen3-30B-A3B-UD-IQ2_XXS.gguf via BigMoeOnEdge CUDA...
"%~dp0bmoe\bmoe-cli-v0.59.0-windows-x86_64\bmoe-cli.exe" -m "%~dp0models\Qwen3-30B-A3B-UD-IQ2_XXS.gguf" --auto -n 128 -p "Explain in two short sentences why Mixture-of-Experts models run faster on small GPUs than dense models."
pause
