# main.py
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
from chess import Board, Move
import pickle
from typing import Optional
import random

app = FastAPI(title="Chess AI", version="1.0.0")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic models for request/response
class MoveRequest(BaseModel):
    fen: str

class MoveResponse(BaseModel):
    success: bool
    move: Optional[str] = None
    fen: Optional[str] = None
    error: Optional[str] = None
    game_over: bool = False
    winner: Optional[str] = None
    reason: Optional[str] = None

class ValidateMoveRequest(BaseModel):
    fen: str
    move: str

class ValidateMoveResponse(BaseModel):
    success: bool
    valid: bool
    fen: Optional[str] = None
    error: Optional[str] = None

# Your model class
class ChessModel(nn.Module):
    def __init__(self, num_classes):
        super(ChessModel, self).__init__()
        self.conv1 = nn.Conv2d(13, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(8 * 8 * 128, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        nn.init.kaiming_uniform_(self.conv1.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.conv2.weight, nonlinearity='relu')
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Global variables for model
model = None
int_to_move = None
device = None

def load_model():
    global model, int_to_move, device
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on device: {device}")
    
    try:
        with open("move_to_int", "rb") as file:
            move_to_int = pickle.load(file)
        
        model = ChessModel(num_classes=len(move_to_int))
        model.load_state_dict(torch.load("50EPOCHS.pth", map_location=device, weights_only=True))
        model.to(device)
        model.eval()
        
        int_to_move = {v: k for k, v in move_to_int.items()}
        print(f"Model loaded successfully! {len(move_to_int)} moves available")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise e

@app.on_event("startup")
async def startup_event():
    load_model()

def board_to_matrix(board: Board):
    matrix = np.zeros((13, 8, 8))
    piece_map = board.piece_map()
    for square, piece in piece_map.items():
        row, col = divmod(square, 8)
        piece_type = piece.piece_type - 1
        piece_color = 0 if piece.color else 6
        matrix[piece_type + piece_color, row, col] = 1
    
    legal_moves = board.legal_moves
    for move in legal_moves:
        to_square = move.to_square
        row_to, col_to = divmod(to_square, 8)
        matrix[12, row_to, col_to] = 1
    
    return matrix

def prepare_input(board: Board):
    matrix = board_to_matrix(board)
    X_tensor = torch.tensor(matrix, dtype=torch.float32).unsqueeze(0)
    return X_tensor

def evaluate_position(board: Board):
    """Simple position evaluation - positive for white, negative for black"""
    piece_values = {
        1: 1,   # Pawn
        2: 3,   # Knight
        3: 3,   # Bishop
        4: 5,   # Rook
        5: 9,   # Queen
        6: 0    # King (not counted in material)
    }
    
    score = 0
    for square in range(64):
        piece = board.piece_at(square)
        if piece:
            value = piece_values.get(piece.piece_type, 0)
            if piece.color:  # White
                score += value
            else:  # Black
                score -= value
    
    return score

def predict_move_smart(board: Board):
    """Smarter move prediction with position evaluation"""
    try:
        X_tensor = prepare_input(board).to(device)
        with torch.no_grad():
            logits = model(X_tensor)
        logits = logits.squeeze(0)
        probabilities = torch.softmax(logits, dim=0).cpu().numpy()
        legal_moves = list(board.legal_moves)
        legal_moves_uci = [move.uci() for move in legal_moves]
        sorted_indices = np.argsort(probabilities)[::-1]
        
        print(f"\n=== AI Thinking ===")
        print(f"Position: {board.fen()}")
        print(f"Current turn: {'White' if board.turn else 'Black'}")
        print(f"Legal moves: {len(legal_moves)}")
        
        # Evaluate current position
        current_eval = evaluate_position(board)
        print(f"Current position evaluation: {current_eval}")
        
        # Analyze top predicted moves
        best_move = None
        best_score = -9999 if board.turn else 9999  # White maximizes, Black minimizes
        move_analysis = []
        
        for move_index in sorted_indices[:20]:  # Check more moves
            move_uci = int_to_move.get(move_index)
            if move_uci and move_uci in legal_moves_uci:
                # Make the move and evaluate resulting position
                test_board = board.copy()
                try:
                    move_obj = Move.from_uci(move_uci)
                    test_board.push(move_obj)
                    
                    # Evaluate the resulting position
                    eval_score = evaluate_position(test_board)
                    probability = probabilities[move_index]
                    
                    move_analysis.append({
                        'move': move_uci,
                        'probability': probability,
                        'evaluation': eval_score,
                        'board': test_board
                    })
                    
                    # For white: choose move with highest evaluation
                    # For black: choose move with lowest evaluation
                    if board.turn:  # White's turn - maximize score
                        if eval_score > best_score:
                            best_score = eval_score
                            best_move = move_uci
                    else:  # Black's turn - minimize score
                        if eval_score < best_score:
                            best_score = eval_score
                            best_move = move_uci
                except Exception as e:
                    print(f"Error testing move {move_uci}: {e}")
                    continue
        
        # Print move analysis
        print("Top move candidates:")
        for i, analysis in enumerate(move_analysis[:5]):
            print(f"  {i+1}. {analysis['move']} (prob: {analysis['probability']:.4f}, eval: {analysis['evaluation']})")
        
        if best_move:
            print(f"Selected move: {best_move} (evaluation: {best_score})")
            
            # Verify the move is legal
            if best_move in legal_moves_uci:
                return best_move
            else:
                print(f"Warning: Selected move {best_move} is not legal!")
        
        # Fallback: choose highest probability legal move
        for move_index in sorted_indices:
            move_uci = int_to_move.get(move_index)
            if move_uci and move_uci in legal_moves_uci:
                print(f"Fallback to highest probability move: {move_uci}")
                return move_uci
        
        # Final fallback: random legal move
        if legal_moves_uci:
            random_move = random.choice(legal_moves_uci)
            print(f"Final fallback to random move: {random_move}")
            return random_move
        
        return None
    
    except Exception as e:
        print(f"Error in predict_move_smart: {e}")
        # Fallback to random move
        legal_moves = list(board.legal_moves)
        legal_moves_uci = [move.uci() for move in legal_moves]
        if legal_moves_uci:
            random_move = random.choice(legal_moves_uci)
            print(f"Error fallback to random move: {random_move}")
            return random_move
        return None

# ======== OPTIMIZATION CODE ========

# Common opening moves for instant response
OPENING_BOOK = {
    # Starting position responses
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1": "e2e4",  # White first move
    
    # Common positions and responses
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1": "e7e5",  # Response to e4
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2": "g1f3",  # e4 e5 -> Nf3
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKBNR b KQkq - 1 2": "b8c6",  # e4 e5 Nf3 -> Nc6
}

def predict_move_fast(board: Board):
    """Fast version that uses opening book and smart neural network"""
    fen = board.fen().split(' ')[0]  # Get just the position part
    
    # First check opening book
    if fen in OPENING_BOOK:
        move = OPENING_BOOK[fen]
        # Verify the move is legal for the current turn
        if board.is_legal(Move.from_uci(move)):
            print(f"Using opening book move: {move}")
            return move
        else:
            print(f"Opening book move {move} is not legal for current position")
    
    # Use smart neural network for intelligent moves
    print("Using smart neural network for move prediction")
    return predict_move_smart(board)

def check_game_state(board: Board):
    """Check if the game is over and return winner info"""
    if board.is_checkmate():
        winner = "black" if board.turn else "white"  # The player who just moved wins
        return True, winner, "checkmate"
    elif board.is_stalemate():
        return True, "draw", "stalemate"
    elif board.is_insufficient_material():
        return True, "draw", "insufficient material"
    elif board.can_claim_draw():
        return True, "draw", "draw claimed"
    
    return False, None, None

# ======== END OPTIMIZATION CODE ========

@app.get("/")
async def read_root():
    return FileResponse("templates/index.html")

@app.post("/get_ai_move", response_model=MoveResponse)
async def get_ai_move(request: MoveRequest):
    try:
        board = Board(request.fen)
        
        # Check if game is already over
        game_over, winner, reason = check_game_state(board)
        if game_over:
            return MoveResponse(
                success=False, 
                error=f"Game over: {reason}",
                game_over=True,
                winner=winner,
                reason=reason
            )
        
        # Use the smart neural network for intelligent moves
        ai_move = predict_move_fast(board)
        
        if ai_move:
            # Validate the move is legal
            try:
                move_obj = Move.from_uci(ai_move)
                if board.is_legal(move_obj):
                    board.push(move_obj)
                    
                    # Check game state after AI move
                    game_over, winner, reason = check_game_state(board)
                    
                    return MoveResponse(
                        success=True,
                        move=ai_move,
                        fen=board.fen(),
                        game_over=game_over,
                        winner=winner,
                        reason=reason
                    )
                else:
                    print(f"AI generated illegal move: {ai_move}")
                    return MoveResponse(
                        success=False,
                        error=f"AI generated illegal move: {ai_move}"
                    )
            except Exception as e:
                print(f"Error validating move {ai_move}: {e}")
                return MoveResponse(
                    success=False,
                    error=f"Invalid move format: {ai_move}"
                )
        else:
            return MoveResponse(
                success=False,
                error="No legal move found"
            )
    
    except Exception as e:
        print(f"Error in get_ai_move: {e}")
        return MoveResponse(
            success=False,
            error=f"Server error: {str(e)}"
        )

@app.post("/validate_move", response_model=ValidateMoveResponse)
async def validate_move(request: ValidateMoveRequest):
    try:
        board = Board(request.fen)
        move_obj = Move.from_uci(request.move)
        
        if board.is_legal(move_obj):
            board.push(move_obj)
            return ValidateMoveResponse(
                success=True,
                valid=True,
                fen=board.fen()
            )
        else:
            return ValidateMoveResponse(
                success=True,
                valid=False
            )
    
    except Exception as e:
        return ValidateMoveResponse(
            success=False,
            error=f"Server error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)