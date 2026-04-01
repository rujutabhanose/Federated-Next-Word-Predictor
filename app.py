"""
Streamlit frontend for Federated Next-Word Predictor
Run from project root: streamlit run app.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_dataset import save_client_datasets
from data.load_daily_dialog import save_daily_dialog_datasets, DATASET_PATH
from model.lstm_model import NextWordLSTM, get_model_params, set_model_params
from utils.tokenizer import SimpleTokenizer
from client.client import NextWordClient

# ── Page config ──────────────────────────────────────────────────────────────
st_import_done = False
try:
    import streamlit as st
    st_import_done = True
except ImportError:
    print("Install streamlit: pip install streamlit")
    sys.exit(1)

st.set_page_config(
    page_title="Federated NWP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Header */
    .main-title {
        font-size: 3.8rem;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.04em;
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0;
    }
    .sub-title {
        color: #cbd5e1;
        font-size: 1.1rem;
        margin-top: 12px;
        margin-bottom: 28px;
        line-height: 1.6;
        max-width: 760px;
    }
    /* Section headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        border-left: 4px solid #8b5cf6;
        padding-left: 12px;
        margin-bottom: 20px;
    }
    .hero-note {
        color: #94a3b8;
        font-size: 0.95rem;
        line-height: 1.75;
        margin-bottom: 32px;
        max-width: 760px;
    }
    .stApp {
        background: linear-gradient(180deg, #020617 0%, #111827 100%);
    }
    .stButton button {
        background-color: #6366f1 !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        padding: 0.9rem 1rem !important;
        font-weight: 700 !important;
    }
    .stTextInput>div>div>input {
        background: #0f172a !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
    }
    .stTextInput>div>label {
        color: #cbd5e1 !important;
    }
    /* Prediction rows */
    .pred-container {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 12px;
    }
    .pred-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid #21262d;
    }
    .pred-row:last-child { border-bottom: none; }
    .pred-rank { color: #6e7681; font-size: 0.8rem; min-width: 28px; }
    .pred-word {
        font-size: 1rem;
        font-weight: 600;
        color: #e6edf3;
        min-width: 120px;
    }
    .pred-bar-wrap {
        flex: 1;
        background: #21262d;
        border-radius: 4px;
        height: 8px;
        overflow: hidden;
    }
    .pred-bar {
        height: 100%;
        background: linear-gradient(90deg, #6366f1, #a5b4fc);
        border-radius: 4px;
        min-width: 3px;
    }
    .pred-pct {
        font-size: 0.82rem;
        color: #6366f1;
        font-weight: 600;
        min-width: 48px;
        text-align: right;
    }
    /* Metric cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #6366f1;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #6e7681;
        margin-top: 2px;
    }
    /* Hide streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_saved_model():
    """Load tokenizer and model from disk if they exist."""
    if not os.path.exists("models/tokenizer.json"):
        return None, None
    tok = SimpleTokenizer()
    tok.load("models/tokenizer.json")
    if not os.path.exists("models/federated_model.pth"):
        return tok, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordLSTM(vocab_size=tok.vocab_size).to(device)
    try:
        model.load_state_dict(
            torch.load("models/federated_model.pth", map_location=device)
        )
    except RuntimeError as exc:
        print(f"Failed to load saved model: {exc}")
        return tok, None
    model.eval()
    return tok, model


def training_generator(
    num_rounds: int,
    num_clients: int,
    num_epochs: int,
    dataset: str = "synthetic",
    samples_per_client: int = 150,
):
    """Runs federated training round-by-round, yielding progress events."""
    if dataset == "daily_dialog":
        yield {"type": "status", "message": "📂 Loading DailyDialog dataset…"}
        save_daily_dialog_datasets(
            num_clients=num_clients,
            samples_per_client=samples_per_client,
        )
    else:
        yield {"type": "status", "message": "⚙️ Generating synthetic client datasets…"}
        save_client_datasets(num_clients=num_clients, samples_per_client=samples_per_client)

    yield {"type": "status", "message": "📝 Building vocabulary…"}
    all_messages = []
    for cid in range(num_clients):
        with open(f"data/clients/client_{cid}.json") as f:
            all_messages.extend(json.load(f)["messages"])

    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(all_messages, min_freq=2)
    os.makedirs("models", exist_ok=True)
    tokenizer.save("models/tokenizer.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordLSTM(vocab_size=tokenizer.vocab_size).to(device)
    global_params = get_model_params(model)
    fit_config = {"epochs": num_epochs, "learning_rate": 0.001}

    yield {"type": "status", "message": f"🚀 Starting {num_rounds} federated rounds with {num_clients} clients…"}

    for round_num in range(1, num_rounds + 1):
        fit_results, train_losses = [], []

        for cid in range(num_clients):
            client = NextWordClient(
                client_id=cid, model=model,
                tokenizer=tokenizer, device=device, seq_length=5,
            )
            updated_params, n_ex, metrics = client.fit(global_params, fit_config)
            fit_results.append((updated_params, n_ex))
            train_losses.append(metrics.get("train_loss", 0))

        # FedAvg aggregation
        total = sum(n for _, n in fit_results)
        global_params = [
            sum(p[i] * n / total for p, n in fit_results)
            for i in range(len(fit_results[0][0]))
        ]
        set_model_params(model, global_params)

        eval_losses, eval_accs = [], []
        for cid in range(num_clients):
            client = NextWordClient(
                client_id=cid, model=model,
                tokenizer=tokenizer, device=device, seq_length=5,
            )
            loss, _, eval_metrics = client.evaluate(global_params, {})
            eval_losses.append(loss)
            eval_accs.append(eval_metrics.get("accuracy", 0))

        yield {
            "type": "round",
            "round": round_num,
            "total_rounds": num_rounds,
            "train_loss": float(np.mean(train_losses)),
            "eval_loss": float(np.mean(eval_losses)),
            "accuracy": float(np.mean(eval_accs)),
        }

    torch.save(model.state_dict(), "models/federated_model.pth")
    yield {"type": "done", "tokenizer": tokenizer, "model": model}


def predict(tokenizer, model, text: str, top_k: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = tokenizer.tokenize(text)
    indices = tokenizer.encode(tokens)
    seq_length = 5
    pad_id = tokenizer.word2idx.get("<PAD>", 0)

    if len(indices) < seq_length:
        indices = [pad_id] * (seq_length - len(indices)) + indices
    elif len(indices) > seq_length:
        indices = indices[-seq_length:]

    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor([indices]).to(device)
        output, _ = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        top_probs, top_indices = torch.topk(probs[0], top_k)

    return [
        (tokenizer.idx2word.get(idx.item(), "<UNK>"), float(prob))
        for prob, idx in zip(top_probs, top_indices)
    ]


# ── Page header ───────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🧠 Federated Next-Word Predictor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Distributed LSTM trained with Federated Averaging (FedAvg) &nbsp;·&nbsp; '
    'Data never leaves each client &nbsp;·&nbsp; Privacy-preserving</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-note">Generate per-client conversational data, run privacy-aware federated training rounds, and explore next-word predictions from the trained global model.</p>',
    unsafe_allow_html=True,
)

tab_train, tab_predict = st.tabs(["🏋️  Training", "🔮  Prediction"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TRAINING
# ══════════════════════════════════════════════════════════════════════════════
with tab_train:
    cfg_col, vis_col = st.columns([1, 2], gap="large")

    with cfg_col:
        st.markdown('<p class="section-header">Configuration</p>', unsafe_allow_html=True)
        num_rounds  = st.slider("Training Rounds",    min_value=1,  max_value=30, value=10)
        num_clients = st.slider("Number of Clients",  min_value=2,  max_value=10, value=5)
        num_epochs  = st.slider("Epochs per Round",   min_value=1,  max_value=20, value=5)

        st.markdown("---")
        st.markdown("**Dataset**")
        daily_dialog_available = os.path.exists(DATASET_PATH)
        dataset_options = ["Synthetic (built-in)"]
        if daily_dialog_available:
            dataset_options.append("DailyDialog (real conversations)")
        dataset_choice = st.radio(
            "Data source",
            dataset_options,
            label_visibility="collapsed",
        )
        use_daily_dialog = "DailyDialog" in dataset_choice

        if use_daily_dialog:
            samples_per_client = st.slider(
                "Utterances per client", min_value=200, max_value=5000,
                value=1000, step=200,
                help="More = better accuracy, slower training",
            )
        else:
            samples_per_client = st.slider(
                "Samples per client", min_value=50, max_value=500,
                value=150, step=50,
            )

        st.markdown("---")
        st.markdown("**Client Data Distribution**")
        if use_daily_dialog:
            client_info_dd = {
                0: "70% neutral · 30% positive",
                1: "60% positive · 40% neutral",
                2: "50% negative · 50% neutral",
                3: "60% surprise · 40% neutral",
                4: "25% each group (balanced)",
            }
            for cid in range(min(num_clients, 5)):
                st.caption(f"Client {cid}: {client_info_dd.get(cid, 'mixed emotions')}")
        else:
            client_info_syn = {
                0: "70% casual · 30% social",
                1: "60% professional · 40% tech",
                2: "50% social · 50% casual",
                3: "70% tech · 30% professional",
                4: "25% each style (balanced)",
            }
            for cid in range(min(num_clients, 5)):
                st.caption(f"Client {cid}: {client_info_syn.get(cid, 'mixed styles')}")

        st.markdown("---")
        start_btn = st.button("▶  Start Training", type="primary", use_container_width=True)

    with vis_col:
        st.markdown('<p class="section-header">Training Progress</p>', unsafe_allow_html=True)

        if start_btn:
            status_box    = st.empty()
            progress_bar  = st.progress(0, text="Initializing…")
            metrics_list  = []
            chart_area    = st.empty()
            final_metrics = st.empty()

            for event in training_generator(
                num_rounds, num_clients, num_epochs,
                dataset="daily_dialog" if use_daily_dialog else "synthetic",
                samples_per_client=samples_per_client,
            ):
                if event["type"] == "status":
                    status_box.info(event["message"])

                elif event["type"] == "round":
                    metrics_list.append(event)
                    pct = event["round"] / num_rounds
                    progress_bar.progress(
                        pct,
                        text=f"Round {event['round']}/{num_rounds}  —  "
                             f"Eval Loss: {event['eval_loss']:.4f}  |  "
                             f"Accuracy: {event['accuracy']*100:.1f}%",
                    )

                    df = pd.DataFrame(metrics_list).set_index("round")
                    with chart_area.container():
                        c1, c2 = st.columns(2)
                        with c1:
                            st.caption("📉 Loss over rounds")
                            st.line_chart(
                                df[["train_loss", "eval_loss"]],
                                color=["#6366f1", "#f59e0b"],
                                height=200,
                            )
                        with c2:
                            st.caption("📈 Accuracy over rounds (%)")
                            st.line_chart(
                                df[["accuracy"]].apply(lambda x: x * 100),
                                color=["#22c55e"],
                                height=200,
                            )

                elif event["type"] == "done":
                    progress_bar.progress(1.0, text="✅  Training complete!")
                    status_box.success(
                        "🎉 Federated training finished! Model saved to `models/federated_model.pth`. "
                        "Switch to the **Prediction** tab to try it out."
                    )
                    last = metrics_list[-1] if metrics_list else {}
                    with final_metrics.container():
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Final Eval Loss", f"{last.get('eval_loss', 0):.4f}")
                        m2.metric("Final Accuracy",  f"{last.get('accuracy', 0)*100:.1f}%")
                        m3.metric("Rounds Completed", num_rounds)

        else:
            st.info(
                "Configure the parameters on the left, then click **▶ Start Training** "
                "to launch federated learning across the synthetic client datasets."
            )
            if os.path.exists("models/federated_model.pth"):
                st.success("✅ A pre-trained model is already available — try the **Prediction** tab!")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    # Always load fresh from disk so we pick up newly trained models
    tokenizer, model = load_saved_model()

    top_col, _ = st.columns([3, 1])
    with top_col:
        st.markdown('<p class="section-header">Next-Word Prediction</p>', unsafe_allow_html=True)

    if model is None:
        st.warning(
            "⚠️ No trained model found. Head to the **Training** tab and run training first, "
            "or ensure `models/federated_model.pth` exists."
        )
    else:
        st.markdown(f"Model loaded · Vocabulary: **{tokenizer.vocab_size} tokens**")
        st.markdown("")

        input_col, btn_col, k_col = st.columns([4, 1, 1])
        with input_col:
            input_text = st.text_input(
                "Your phrase",
                placeholder="e.g.  hey how are you",
                label_visibility="collapsed",
            )
        with btn_col:
            predict_btn = st.button("🔮  Predict", type="primary", use_container_width=True)
        with k_col:
            top_k = st.selectbox("Top-K", [3, 5, 7, 10], index=1, label_visibility="collapsed")

        if predict_btn:
            if not input_text.strip():
                st.warning("Please enter some text first.")
            else:
                results = predict(tokenizer, model, input_text.strip(), top_k=top_k)

                st.markdown(
                    f"**Predictions after:** &nbsp; *\"{input_text.strip()}\"* &nbsp;`___`",
                    unsafe_allow_html=True,
                )

                rows_html = ""
                for i, (word, prob) in enumerate(results, 1):
                    bar_pct = prob * 100
                    rows_html += f"""
                    <div class="pred-row">
                        <span class="pred-rank">#{i}</span>
                        <span class="pred-word">{word}</span>
                        <div class="pred-bar-wrap">
                            <div class="pred-bar" style="width:{bar_pct:.1f}%"></div>
                        </div>
                        <span class="pred-pct">{bar_pct:.1f}%</span>
                    </div>"""

                st.markdown(
                    f'<div class="pred-container">{rows_html}</div>',
                    unsafe_allow_html=True,
                )

        # Quick-test examples
        st.markdown("---")
        st.markdown("**Try these examples:**")
        examples = [
            "hey how are you",
            "the meeting is scheduled",
            "the code is working",
            "have a great",
            "can't wait for the",
        ]
        ex_cols = st.columns(len(examples))
        for col, ex in zip(ex_cols, examples):
            with col:
                if st.button(f'"{ex}"', use_container_width=True):
                    if model:
                        results = predict(tokenizer, model, ex, top_k=5)
                        st.markdown(f"**After:** *\"{ex}\"*")
                        rows_html = ""
                        for i, (word, prob) in enumerate(results, 1):
                            bar_pct = prob * 100
                            rows_html += f"""
                            <div class="pred-row">
                                <span class="pred-rank">#{i}</span>
                                <span class="pred-word">{word}</span>
                                <div class="pred-bar-wrap">
                                    <div class="pred-bar" style="width:{bar_pct:.1f}%"></div>
                                </div>
                                <span class="pred-pct">{bar_pct:.1f}%</span>
                            </div>"""
                        st.markdown(
                            f'<div class="pred-container">{rows_html}</div>',
                            unsafe_allow_html=True,
                        )
