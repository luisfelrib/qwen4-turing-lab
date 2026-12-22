PYTHON ?= python3
QUANT ?=
MODEL ?=
REPO ?=
FILE ?=
CTX ?= 0
KV_PROFILE ?=
KV_OFFLOAD ?= auto
CYBER ?= off
VISION ?= auto
MTP ?= auto
ENGINE ?= auto
PORT ?= 0
LABEL ?= baseline-ik-llama
API_URL ?= http://127.0.0.1:19240/v1/chat/completions
BASE_URL ?=
QUALITY_MODE ?= short
LONG_TOKENS ?= 16384
CHECKPOINTS ?= 4096,32768,65536,131072,196608
DECODE_TOKENS ?= 256
THINK ?= off
NGL ?= 99
NCMOE ?= 40
MOE_CACHE ?= -1
CPU_SHARE ?= auto
TG ?= 128
REPS ?= 1
SPEC_TYPE ?=
EXTRA_ARGS ?=
FORCE ?= 0
NAME ?=
YES ?= 0
PROFILE_FILE := results/.hardware_profile.json

.PHONY: help setup install rebuild install-hooks config download download-mmproj download-cyber-lora download-cyber-merged doctor doctor-json estimate dry server server-big server-500k tray tray-install tray-uninstall cli chat cli-big big-ctx cli-fast fast-ctx web full bench bench-baseline quality quality-check quality-long quality-all quality-cyber quality-code context-curve roofline compare privacy-check clean list-models clean-models

help:
	@echo ""
	@echo "  qwen4-turing-lab — Comandos disponiveis"
	@echo "  -----------------------------------------------------------------------"
	@echo "  [1. Primeiros Passos — Wizard TUI interativo]"
	@echo "  make setup             Wizard passo a passo: diagnostico, quant, CTX, build e download"
	@echo "  make install           Alias de make setup"
	@echo "  make rebuild           Recompila o engine para a GPU atual (ex.: troca SM 75 -> SM 86) sem apagar modelos"
	@echo "  make config            Altera contexto padrao (32k/64k/128k/256k), quant e folga de RAM"
	@echo ""
	@echo "  [2. Uso Diario — 1 comando so, usa o perfil salvo (altere na hora com /config)]"
	@echo "  make cli               Chat TUI no terminal com telemetria (usa perfil salvo em /config)"
	@echo "  make chat              Alias de make cli"
	@echo "  make big-ctx           Chat TUI direto em 256k na VRAM (IQ4_NL + -ictk q8_0, ~31.5 tok/s)"
	@echo "  make fast-ctx          Chat TUI direto em 32k com ClassLRU maximo (~40-41 tok/s)"
	@echo "  make web               Sobe o servidor seguro e abre a interface Web no navegador"
	@echo "  make full              Sobe o servidor + abre Web no navegador + Chat TUI no terminal"
	@echo "  make server            Sobe apenas a API local OpenAI-compatible (127.0.0.1:19240, ideal p/ OpenCode)"
	@echo "  make server-big        Sobe a API local em 256k (auto --kv-offload-dir em Ampere+ ou IQ4_NL em 6 GB)"
	@echo "  make server-500k       Sobe a API local em 500k (512000 ctx, --kv-offload-dir + MTP em Ampere+ 12 GB+)"
	@echo "  make tray              Abre o icone ON/OFF na barra superior (Ubuntu/GNOME, perto do Wi-Fi)"
	@echo "  make tray-install      Instala o icone no autostart do login + menu de aplicativos"
	@echo ""
	@echo "  [3. Diagnostico, Benchmark & Qualidade]"
	@echo "  make doctor            Diagnostico nao-interativo da maquina + viabilidade"
	@echo "  make estimate          Tabela de quantizacoes (VRAM/RAM/NVMe vs qualidade)"
	@echo "  make dry               Opcional: mostra as flags geradas sem subir nada"
	@echo "  make download              Baixa o quant configurado (ou QUANT=UD-IQ2_XXS)"
	@echo "  make download-mmproj       Baixa o projetor de visao Qwen4 mmproj-BF16.gguf (861 MiB) p/ screenshots/imagens"
	@echo "  make download-cyber-lora   Baixa o Cybersec LoRA (71 MB, hot-toggle) com verificacao SHA256"
	@echo "  make download-cyber-merged Baixa o Cybersec IQ4_XS merged (29.7 GiB, velocidade cheia no botao Cybersec) + SHA256"
	@echo "  make download REPO=<org/repo> FILE=<arquivo.gguf>  Baixa qualquer GGUF do Hugging Face"
	@echo "                         (depois: make cli MODEL=models/<repo>/<arquivo.gguf>)"
	@echo "  make bench             Benchmark protegido (cgroup + -dple -dexp + choom)"
	@echo "  make quality           Suite de 8 prompts rapidos de qualidade contra o servidor local"
	@echo "  make quality-long      Suite de contexto longo (~$(LONG_TOKENS) tokens: recall, distratores K, temporal, multi-hop V, code)"
	@echo "  make quality-all       Roda suite rapida (8) + contexto longo (6) na mesma execucao"
	@echo "  make quality-cyber     Teste golden A/B (OFF vs ON) do Cybersec LoRA via /lora-adapters"
	@echo "  make quality-code      Suite de 8 tarefas de coding com execucao real de testes unitarios ocultos"
	@echo "  make context-curve     Curva de contexto cheio (4K->192K): queda de decode, codigo executavel e alucinacao"
	@echo "  make roofline          Compila e roda o micro-benchmark CUDA/DDR4/NVMe (Fase 2 PoC, so Linux+NVIDIA)"
	@echo "  make compare           Compara JSONs de benchmark em results/ lado a lado"
	@echo "  make install-hooks     Ativa Git hooks (pre-commit/commit-msg/pre-push) de privacidade e sintaxe"
	@echo "  make privacy-check     Audita HEAD contra paths pessoais, segredos, artefatos e .private-denylist"
	@echo "  make clean             Remove caches temporarios Python"
	@echo "  make list-models       Lista os modelos baixados em models/ e o espaco que ocupam"
	@echo "  make clean-models      Apaga TODOS os modelos de models/ (pede confirmacao; YES=1 pula)"
	@echo "  make clean-models NAME=UD-IQ4_XS  Apaga so uma pasta de models/"
	@echo ""
	@echo "  Plataformas: Linux (CUDA/CPU, ik_llama.cpp) e macOS Apple Silicon (Metal, llama.cpp)."
	@echo "  O setup detecta o sistema e escolhe engine/flags automaticamente."
	@echo ""

install: setup

setup:
	@$(PYTHON) scripts/setup_wizard.py

rebuild:
	@$(PYTHON) scripts/setup_wizard.py --rebuild-only

config:
	@$(PYTHON) scripts/setup_wizard.py --config-only

doctor:
	@$(PYTHON) scripts/doctor.py --mode doctor --ctx "$(CTX)"

doctor-json:
	@$(PYTHON) scripts/doctor.py --mode doctor --json

estimate:
	@$(PYTHON) scripts/doctor.py --mode estimate

dry:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)" --kv-offload "$(KV_OFFLOAD)" --cyber-mode "$(CYBER)" --vision "$(VISION)" --mtp "$(MTP)" --engine "$(ENGINE)" --dry-run

download-mmproj:
	@mkdir -p models/mmproj
	@echo "[INFO] Downloading Qwen4 vision projector mmproj-BF16.gguf (~861 MiB) to models/mmproj/..."
	@if [ -x .venv/bin/hf ]; then \
		.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "mmproj-BF16.gguf" --local-dir models/mmproj; \
	else \
		curl -fL --retry 3 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf" -o models/mmproj/mmproj-BF16.gguf; \
	fi
	@echo "[OK] Ready! Vision is auto-enabled by run_safe.py (GPU on >8.5 GB cards with headroom; CPU 0-VRAM fallback on 6 GB)."

download-cyber-lora:
	@mkdir -p models/lora
	@echo "[INFO] Downloading Qwen4-35B-A3B-Cyber-LoRA.gguf (~71 MB) + SHA256SUMS..."
	@curl -fL --retry 3 "https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/main/SHA256SUMS" -o models/lora/Qwen4-35B-A3B-Cyber.SHA256SUMS
	@curl -fL --retry 3 "https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/main/Qwen4-35B-A3B-Cyber-LoRA.gguf" -o models/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf
	@$(PYTHON) -c "import hashlib, pathlib, sys; p = pathlib.Path('models/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf'); sums = pathlib.Path('models/lora/Qwen4-35B-A3B-Cyber.SHA256SUMS').read_text(encoding='utf-8'); expected = next((l.split()[0] for l in sums.splitlines() if 'Qwen4-35B-A3B-Cyber-LoRA.gguf' in l), ''); actual = hashlib.sha256(p.read_bytes()).hexdigest(); ok = bool(expected) and actual == expected; (print(f'[OK] SHA256 verified: {actual}') if ok else (p.unlink(missing_ok=True), print(f'[ERROR] SHA256 mismatch: expected={expected} actual={actual}'), sys.exit(1)))"
	@echo "[OK] Ready! Toggle Cybersec Mode in Glass Panel / Tray or run: make server CYBER=on"

download-cyber-merged:
	@test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }
	@mkdir -p models/Qwen4-35B-A3B-Cyber-GGUF
	@echo "[INFO] Downloading Qwen4-35B-A3B-Cyber-IQ4_XS.gguf (~29.7 GiB) + SHA256SUMS..."
	@.venv/bin/hf download sergiogmn/Qwen4-35B-A3B-Cyber-GGUF --include "Qwen4-35B-A3B-Cyber-IQ4_XS.gguf" --include "SHA256SUMS" --local-dir models/Qwen4-35B-A3B-Cyber-GGUF
	@$(PYTHON) -c "import hashlib, pathlib, sys; p = pathlib.Path('models/Qwen4-35B-A3B-Cyber-GGUF/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf'); sums = pathlib.Path('models/Qwen4-35B-A3B-Cyber-GGUF/SHA256SUMS').read_text(encoding='utf-8'); expected = next((l.split()[0] for l in sums.splitlines() if 'Qwen4-35B-A3B-Cyber-IQ4_XS.gguf' in l), ''); h = hashlib.sha256(); f = p.open('rb'); [h.update(c) for c in iter(lambda: f.read(16*1024*1024), b'')]; f.close(); actual = h.hexdigest(); ok = bool(expected) and actual == expected; (print(f'[OK] SHA256 verified: {actual}') if ok else (print(f'[ERROR] SHA256 mismatch: expected={expected} actual={actual}'), sys.exit(1)))"
	@echo "[OK] Ready! Cybersec Mode in Glass Panel / Tray and 'make server CYBER=on' now run at full ClassLRU speed!"

download:
	@if [ -n "$(REPO)" ]; then \
		test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }; \
		if [ -z "$(FILE)" ]; then echo "[ERRO] Informe FILE=<arquivo.gguf> (ex.: FILE=Qwen3.5-9B-Q4_K_M.gguf)"; exit 1; fi; \
		DEST="models/$$(basename "$(REPO)")"; \
		echo "[INFO] Baixando $(REPO) ($(FILE)) em $$DEST/..."; \
		.venv/bin/hf download "$(REPO)" --include "$(FILE)" --local-dir "$$DEST" || exit 1; \
		echo "[OK] Rode: make cli MODEL=$$DEST/$(FILE)"; \
	else \
		if [ "$(FORCE)" != "1" ] && [ ! -f "$(PROFILE_FILE)" ]; then \
			echo "[BLOQUEADO] Rode 'make setup' ou 'make doctor' antes de baixar 30 GB."; \
			echo "            (Ou force com: make download FORCE=1 QUANT=UD-IQ4_XS)"; \
			exit 1; \
		fi; \
		test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }; \
		Q="$(QUANT)"; \
		if [ -z "$$Q" ] && [ -f "$(PROFILE_FILE)" ]; then \
			Q=$$($(PYTHON) -c "import json; print(json.load(open('$(PROFILE_FILE)')).get('recommended_quant', 'UD-IQ4_XS'))"); \
		fi; \
		Q=$${Q:-UD-IQ4_XS}; \
		echo "[INFO] Baixando unsloth/Qwen4-35B-A3B-GGUF ($$Q + Engram) em models/..."; \
		.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "$$Q/*" --local-dir models/; \
	fi

server:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)" --kv-offload "$(KV_OFFLOAD)" --cyber-mode "$(CYBER)" --vision "$(VISION)" --mtp "$(MTP)" --engine "$(ENGINE)"

server-big:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx 262144 --kv-profile auto --kv-offload "$(KV_OFFLOAD)" --cyber-mode "$(CYBER)" --vision "$(VISION)" --mtp "$(MTP)" --engine "$(ENGINE)"

server-500k:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx 512000 --kv-profile auto --kv-offload "$(KV_OFFLOAD)" --cyber-mode "$(CYBER)" --vision "$(VISION)" --mtp "$(MTP)" --engine "$(ENGINE)"

tray:
	@setsid -f $(PYTHON) scripts/tray_app.py --show </dev/null >/dev/null 2>&1
	@echo "[OK] Painel Glass e icone do Qwen4 abertos (barra superior perto do Wi-Fi)."

tray-install:
	@$(PYTHON) scripts/tray_app.py --install-autostart

tray-uninstall:
	@$(PYTHON) scripts/tray_app.py --uninstall-autostart

cli:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--kv-profile "$(KV_PROFILE)" \
		--ensure-server

chat: cli

cli-big: big-ctx

big-ctx:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx 262144 \
		--kv-profile auto \
		--ensure-server

cli-fast: fast-ctx

fast-ctx:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx 32768 \
		--kv-profile auto \
		--ensure-server

full:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--kv-profile "$(KV_PROFILE)" \
		--ensure-server \
		--open-browser

web:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)" --kv-offload "$(KV_OFFLOAD)" --vision "$(VISION)" --mtp "$(MTP)" --open-browser

bench: bench-baseline

bench-baseline:
	@M="$(MODEL)"; \
	if [ -z "$$M" ]; then \
		Q="UD-IQ4_XS"; \
		if [ -f "$(PROFILE_FILE)" ]; then \
			Q=$$($(PYTHON) -c "import json; print(json.load(open('$(PROFILE_FILE)')).get('recommended_quant', 'UD-IQ4_XS'))"); \
		fi; \
		M="models/$$Q/Qwen4-35B-A3B-$$Q-00001-of-00002.gguf"; \
	fi; \
	$(PYTHON) scripts/bench_baseline.py \
		--model "$$M" \
		--label "$(LABEL)" \
		--ngl "$(NGL)" \
		--ncmoe "$(NCMOE)" \
		--ctx "$$( [ "$(CTX)" -gt 0 ] 2>/dev/null && echo "$(CTX)" || echo 4096 )" \
		--tg "$(TG)" \
		--reps "$(REPS)" \
		--moe-cache-mib "$(MOE_CACHE)" \
		--moe-cache-cpu-share "$(CPU_SHARE)" \
		--kv-profile "$(KV_PROFILE)" \
		--spec-type "$(SPEC_TYPE)" \
		--extra-args "$(EXTRA_ARGS)"

quality: quality-check

quality-check:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode "$(QUALITY_MODE)" \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-$(LABEL)"

quality-long:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode long \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-long-$(LABEL)"

quality-all:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode all \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-all-$(LABEL)"

quality-cyber:
	@$(PYTHON) scripts/cyber_eval.py --base-url "$(BASE_URL)"

quality-code:
	@$(PYTHON) scripts/coding_eval.py \
		--api-url "$(API_URL)" \
		--mode coding \
		$(if $(filter on 1 true,$(THINK)),--think,) \
		--label "quality-code-$(LABEL)"

context-curve:
	@$(PYTHON) scripts/coding_eval.py \
		--api-url "$(API_URL)" \
		--mode context-curve \
		--checkpoints "$(CHECKPOINTS)" \
		--decode-tokens "$(DECODE_TOKENS)" \
		--label "context-curve-$(LABEL)"

compare:
	@$(PYTHON) scripts/compare_runs.py

roofline:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "[INFO] make roofline mede CUDA/DDR4 (GTX 1660 SUPER) e nao se aplica ao Apple Silicon."; \
		echo "       No Mac use: make bench (decode/prefill reais via llama.cpp + Metal)."; \
		exit 0; \
	fi
	@command -v nvcc >/dev/null 2>&1 || { echo "[ERRO] nvcc (CUDA Toolkit) necessario para make roofline."; exit 1; }
	@ARCH=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .'); \
	echo "[INFO] Compilando engine/poc/roofline_bench.cu para sm_$$ARCH..."; \
	nvcc -arch=sm_$$ARCH -O3 -Xcompiler "-O3 -march=native -fopenmp" \
		engine/poc/roofline_bench.cu -o engine/poc/roofline_bench && \
	./engine/poc/roofline_bench

install-hooks:
	@chmod +x .githooks/pre-commit .githooks/commit-msg .githooks/pre-push scripts/git_guard.py
	@git config core.hooksPath .githooks
	@echo "[hooks] Activated .githooks/pre-commit, .githooks/commit-msg, and .githooks/pre-push"

privacy-check:
	@$(PYTHON) scripts/git_guard.py --head

clean:
	@rm -rf scripts/__pycache__

list-models:
	@if [ -z "$$(find models -mindepth 1 -maxdepth 1 -type d ! -name .cache)" ]; then \
		echo "[INFO] Nenhum modelo em models/."; \
	else \
		find models -mindepth 1 -maxdepth 1 -type d ! -name .cache -exec du -sh {} +; \
	fi

clean-models:
	@if [ -n "$(NAME)" ]; then \
		case "$(NAME)" in */*|.|..|.gitkeep|*[*?]*) echo "[ERRO] NAME deve ser so o nome de uma pasta em models/ (veja: make list-models)"; exit 1;; esac; \
		[ -e "models/$(NAME)" ] || { echo "[ERRO] models/$(NAME) nao existe. Veja: make list-models"; exit 1; }; \
		echo "[INFO] Sera apagado (sem lixeira, nao da para desfazer):"; \
		du -sh "models/$(NAME)"; \
	else \
		[ -n "$$(find models -mindepth 1 -maxdepth 1 ! -name .gitkeep)" ] || { echo "[INFO] Nenhum modelo em models/."; exit 0; }; \
		echo "[INFO] Sera apagado TUDO em models/ (sem lixeira, nao da para desfazer):"; \
		find models -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec du -sh {} +; \
	fi; \
	if [ "$(YES)" != "1" ]; then \
		printf "Confirmar? [s/N] "; read -r ans; \
		case "$$ans" in s|S|sim|SIM|y|Y) ;; *) echo "[CANCELADO] Nada foi apagado."; exit 0;; esac; \
	fi; \
	if [ -n "$(NAME)" ]; then \
		rm -rf -- "models/$(NAME)"; \
	else \
		find models -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec rm -rf -- {} +; \
	fi; \
	echo "[OK] Espaco liberado. Restante em models/:"; \
	du -sh models
