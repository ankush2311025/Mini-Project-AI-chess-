# ♟️ Chess AI – Neural Network Powered Chess Engine  
A modern chess engine built using **FastAPI**, **PyTorch**, and a lightweight convolutional neural network (CNN).  
The project includes a fully interactive **drag-and-drop chess UI**, smart AI move prediction, opening book logic, and a responsive web interface.

---

# 🚀 Live Demo  
👉 https://mini-project-ai-chess.onrender.com/

---

# 🧠 What is Chess AI?

This project combines:

- A **PyTorch CNN model** trained on 2.5M Lichess positions  
- FastAPI backend for move prediction  
- Chessboard.js frontend for smooth gameplay  
- Opening book for instant early-game moves  
- Position evaluation to correct weak neural moves  

This results in a fast, lightweight, and playable chess AI engine.

---

# 🏗️ System Architecture

### **Flowchart — How the AI Works**

         ┌────────────────────┐
         │  User Makes Move   │
         └─────────┬──────────┘
                   │ FEN
                   ▼
          ┌───────────────────┐
          │  FastAPI Backend  │
          └───────┬──────────┘
                  │
                  ▼
  ┌───────────────────────────────────────┐
  │ 1. Opening Book Check                 │
  └───────┬──────────────────────────────┘
          │ Miss
          ▼
  ┌───────────────────────────────────────┐
  │ 2. Neural Network Prediction           │
  │    • CNN outputs move probabilities    │
  │    • Map integer → UCI move            │
  └───────┬──────────────────────────────┘
          │
          ▼
  ┌───────────────────────────────────────┐
  │ 3. Position Evaluation                 │
  │    • Material scoring                  │
  │    • Choose best eval for side-to-move │
  └───────┬──────────────────────────────┘
          │
          ▼
  ┌───────────────────────────────────────┐
  │ 4. Move Validation                     │
  │    • Ensure legal move                 │
  │    • Fallbacks (probability/random)    │
  └───────┬──────────────────────────────┘
          │
          ▼
    ┌───────────────┐
    │  Return Move   │
    └───────────────┘

---

# 🔧 Tech Stack

### **Backend**
- **FastAPI** — High-performance Python API framework  
- **PyTorch** — Neural network inference  
- **python-chess** — FEN handling, move generation, legality checks  
- **Uvicorn** — ASGI server  

### **Frontend**
- **HTML, CSS, JavaScript**
- **Chessboard.js** — drag-and-drop chess UI  
- **Chess.js** — validates user moves & manages game state  

### **AI / ML**
- PyTorch CNN with:
  - 2 convolution layers
  - 2 fully connected layers
  - 13-channel board encoding  
- Trained on **2.5 million+** elite Lichess positions  

---

# ⚡ Optimization Techniques Used

### **1️⃣ Opening Book Cache**
Instant responses for popular opening moves  
✔ Reduces inference time  
✔ Improves accuracy in early game  

### **2️⃣ Neural Move Ranking Strategy**
Sorted predictions based on:
- **Softmax probability**
- **Material evaluation**  
- **Legality checking**

Combines machine learning + classical evaluation.

### **3️⃣ Position Evaluation Heuristic**
Material-based scoring:
Pawn = 1
Knight = 3
Bishop = 3
Rook = 5
Queen = 9
Used to choose the best resulting position.

### **4️⃣ Smart Fail-Safe System**
If AI prediction fails:
- Pick best legal move  
- Else pick random legal move  
⚠️ Ensures AI NEVER crashes during a game.

### **5️⃣ Preloading Model at Startup**
Model loads **once** at server startup:

```python
@app.on_event("startup")
async def startup_event():
    load_model()
chess-ai/
├── main.py                  # FastAPI backend engine
├── 50EPOCHS.pth             # Trained PyTorch model
├── move_to_int              # Move-encoding dictionary
├── requirements.txt         # Dependencies
├── Procfile                 # (For Render deployment)
├── templates/
│   └── index.html           # UI
└── static/
    ├── css/style.css        # Styling
    └── js/script.js         # Frontend logic
git clone https://github.com/ankush2311025/Mini-Project-AI-chess-.git
cd Mini-Project-AI-chess-
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
🧠 Neural Network Architecture
ChessModel(
  Conv2d(13, 64, 3)
  Conv2d(64, 128, 3)
  Flatten()
  Linear(8192, 256)
  Linear(256, num_moves)
)
🔮 Future Improvements

MCTS (Monte Carlo Tree Search)

Difficulty levels

Opening book expansion

Reinforcement training (AlphaZero-like)

Evaluation bar

Puzzle solving mode

Cloud GPU training
🤝 Contributing

Pull Requests are welcome!
Star ⭐ the repo if you like the project!
