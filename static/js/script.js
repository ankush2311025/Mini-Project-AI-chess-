// static/js/script.js
document.addEventListener('DOMContentLoaded', function() {
    console.log('Chess game initializing...');
    
    // Initialize game state
    let game = new Chess();
    let board = null;
    let moveHistory = [];
    let isPlayerTurn = true;
    let boardOrientation = 'white';
    let gameActive = true;

    // Initialize the chess board
    function initBoard() {
        const config = {
            draggable: true,
            position: 'start',
            onDragStart: onDragStart,
            onDrop: onDrop,
            onSnapEnd: onSnapEnd,
            orientation: boardOrientation,
            pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png'
        };
        
        board = Chessboard('board', config);
        console.log('Chess board initialized');
    }

    // Event handlers
    function bindEvents() {
        document.getElementById('newGameBtn').addEventListener('click', newGame);
        document.getElementById('undoBtn').addEventListener('click', undoMove);
        document.getElementById('flipBtn').addEventListener('click', flipBoard);
    }

    function onDragStart(source, piece, position, orientation) {
        // Only allow moves when it's player's turn and game is active
        if (!isPlayerTurn || !gameActive) return false;
        
        // Only pick up pieces for the side to move
        if ((game.turn() === 'w' && piece.search(/^b/) !== -1) ||
            (game.turn() === 'b' && piece.search(/^w/) !== -1)) {
            return false;
        }
        return true;
    }

    function onDrop(source, target) {
        if (!gameActive) return 'snapback';
        
        // See if the move is legal
        const move = game.move({
            from: source,
            to: target,
            promotion: 'q'
        });

        // Illegal move
        if (move === null) {
            return 'snapback';
        }

        console.log('Player moved:', move.san);
        moveHistory.push(move);
        updateMoveHistory();
        isPlayerTurn = false;
        updateStatus();

        // Update board immediately
        board.position(game.fen());

        // Check if player won
        if (game.in_checkmate()) {
            endGame('white', 'checkmate');
            return true;
        } else if (game.in_draw()) {
            endGame('draw', 'draw');
            return true;
        } else if (game.in_stalemate()) {
            endGame('draw', 'stalemate');
            return true;
        }

        // Make AI move after a short delay
        setTimeout(makeAIMove, 100);
        
        return true;
    }

    function onSnapEnd() {
        board.position(game.fen());
    }

    async function makeAIMove() {
        if (!gameActive) return;
        
        console.log('AI thinking...');
        document.getElementById('status').textContent = 'AI thinking...';
        
        try {
            const currentFEN = game.fen();
            console.log('Sending FEN to AI:', currentFEN);
            console.log('Current turn:', game.turn() === 'w' ? 'White' : 'Black');
            
            const response = await fetch('/get_ai_move', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ fen: currentFEN })
            });

            console.log('Response status:', response.status);
            const data = await response.json();
            console.log('AI response data:', data);

            if (data.success && data.move) {
                console.log('AI wants to play:', data.move);
                
                // Try to make the AI move
                try {
                    const move = game.move(data.move);
                    if (move) {
                        console.log('AI successfully moved:', move.san);
                        moveHistory.push(move);
                        
                        // Update the board with AI's move
                        board.position(game.fen());
                        console.log('Board updated with AI move');
                        
                        isPlayerTurn = true;
                        updateStatus();
                        updateMoveHistory();
                        
                        // Check if AI won
                        if (data.game_over) {
                            endGame(data.winner, data.reason);
                        } else if (game.in_checkmate()) {
                            endGame('black', 'checkmate');
                        } else if (game.in_draw()) {
                            endGame('draw', 'draw');
                        }
                    } else {
                        console.error('Invalid AI move:', data.move);
                        console.log('Available moves:', game.moves());
                        console.log('Trying fallback move...');
                        useSmartFallback();
                    }
                } catch (moveError) {
                    console.error('Error executing AI move:', moveError);
                    console.log('Trying fallback move...');
                    useSmartFallback();
                }
            } else if (data.game_over) {
                endGame(data.winner, data.reason);
            } else {
                console.error('AI move failed:', data.error);
                console.log('Trying fallback move...');
                useSmartFallback();
            }
        } catch (error) {
            console.error('Error making AI move:', error);
            console.log('Trying fallback move...');
            useSmartFallback();
        }
    }

    function useSmartFallback() {
        console.log('Using smart fallback move');
        const moves = game.moves({ verbose: true });
        
        if (moves.length === 0) {
            console.log('No legal moves available');
            isPlayerTurn = true;
            updateStatus();
            return;
        }

        // Try to find a good move (prioritize captures and checks)
        let bestMove = null;
        
        // Look for checkmate moves first
        for (const move of moves) {
            const testGame = new Chess(game.fen());
            testGame.move(move);
            if (testGame.in_checkmate()) {
                bestMove = move;
                console.log('Found checkmate move:', move.san);
                break;
            }
        }
        
        // Look for capturing moves
        if (!bestMove) {
            const capturingMoves = moves.filter(m => m.flags.includes('c'));
            if (capturingMoves.length > 0) {
                // Find the highest value capture
                const pieceValues = { 'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9 };
                let bestCapture = null;
                let bestValue = -1;
                
                for (const move of capturingMoves) {
                    const capturedPiece = move.captured;
                    const value = pieceValues[capturedPiece] || 0;
                    if (value > bestValue) {
                        bestValue = value;
                        bestCapture = move;
                    }
                }
                
                if (bestCapture) {
                    bestMove = bestCapture;
                    console.log('Found capture move:', bestCapture.san);
                }
            }
        }
        
        // Look for checking moves
        if (!bestMove) {
            const checkingMoves = moves.filter(m => {
                const testGame = new Chess(game.fen());
                testGame.move(m);
                return testGame.in_check();
            });
            if (checkingMoves.length > 0) {
                bestMove = checkingMoves[0];
                console.log('Found check move:', bestMove.san);
            }
        }
        
        // Fallback to random move
        if (!bestMove) {
            bestMove = moves[Math.floor(Math.random() * moves.length)];
            console.log('Using random move:', bestMove.san);
        }

        // Execute the move
        const move = game.move(bestMove);
        if (move) {
            console.log('Fallback move executed:', move.san);
            moveHistory.push(move);
            board.position(game.fen());
            isPlayerTurn = true;
            updateStatus();
            updateMoveHistory();
            
            // Check game state after move
            if (game.in_checkmate()) {
                endGame('black', 'checkmate');
            } else if (game.in_draw()) {
                endGame('draw', 'draw');
            }
        } else {
            console.error('Fallback move failed');
            isPlayerTurn = true;
            updateStatus();
        }
    }

    function endGame(winner, reason) {
        gameActive = false;
        let message = '';
        
        if (winner === 'white') {
            message = '🎉 You won by ' + reason + '!';
        } else if (winner === 'black') {
            message = '🤖 AI won by ' + reason + '!';
        } else {
            message = '🤝 Game drawn - ' + reason;
        }
        
        // Create game over overlay
        const overlay = document.createElement('div');
        overlay.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.8);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 1000;
            color: white;
            font-size: 2em;
            text-align: center;
            flex-direction: column;
        `;
        
        overlay.innerHTML = `
            <div style="background: #2c3e50; padding: 40px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
                <h1 style="margin: 0 0 20px 0; color: #ecf0f1;">Game Over</h1>
                <p style="margin: 0 0 30px 0; color: #bdc3c7; font-size: 1.2em;">${message}</p>
                <button onclick="this.parentElement.parentElement.remove(); location.reload();" 
                        style="padding: 15px 30px; font-size: 1em; background: #e74c3c; color: white; border: none; border-radius: 8px; cursor: pointer;">
                    Play Again
                </button>
            </div>
        `;
        
        document.body.appendChild(overlay);
        
        // Update status
        document.getElementById('status').textContent = `Game Over - ${message}`;
    }

    function updateStatus() {
        if (!gameActive) return;
        
        let status = '';
        
        if (game.in_checkmate()) {
            status = 'Checkmate! ' + (game.turn() === 'w' ? 'Black wins' : 'White wins');
        } else if (game.in_draw()) {
            status = 'Game drawn';
        } else if (game.in_stalemate()) {
            status = 'Stalemate! Game drawn';
        } else {
            status = (isPlayerTurn ? 'Your turn' : 'AI thinking') + 
                    ' (' + (game.turn() === 'w' ? 'White' : 'Black') + ')';
            
            if (game.in_check()) {
                status += ' - Check';
            }
        }
        
        document.getElementById('status').textContent = status;
    }

    function updateMoveHistory() {
        const moveList = document.getElementById('moveList');
        moveList.innerHTML = '';

        if (moveHistory.length === 0) {
            moveList.innerHTML = '<div class="empty-message">No moves yet</div>';
            return;
        }

        let movesHTML = '';
        for (let i = 0; i < moveHistory.length; i += 2) {
            const moveNumber = Math.floor(i / 2) + 1;
            const whiteMove = moveHistory[i].san;
            const blackMove = moveHistory[i + 1] ? moveHistory[i + 1].san : '';
            
            if (blackMove) {
                movesHTML += `<div class="move-entry"><strong>${moveNumber}.</strong> ${whiteMove} ${blackMove}</div>`;
            } else {
                movesHTML += `<div class="move-entry"><strong>${moveNumber}.</strong> ${whiteMove}</div>`;
            }
        }
        
        moveList.innerHTML = movesHTML;
        moveList.scrollTop = moveList.scrollHeight;
    }

    function newGame() {
        console.log('Starting new game');
        game = new Chess();
        board.position('start');
        moveHistory = [];
        isPlayerTurn = true;
        gameActive = true;
        updateStatus();
        updateMoveHistory();
        
        // Remove any existing game over overlay
        const overlay = document.querySelector('div[style*="position: fixed"]');
        if (overlay) overlay.remove();
    }

    function undoMove() {
        if (moveHistory.length === 0 || !gameActive) return;
        
        // Undo last move
        game.undo();
        moveHistory.pop();
        
        // If it was AI's turn, undo one more move
        if (!isPlayerTurn) {
            game.undo();
            moveHistory.pop();
        }
        
        board.position(game.fen());
        isPlayerTurn = true;
        updateStatus();
        updateMoveHistory();
    }

    function flipBoard() {
        boardOrientation = boardOrientation === 'white' ? 'black' : 'white';
        board.orientation(boardOrientation);
    }

    // Initialize the game
    initBoard();
    bindEvents();
    updateStatus();
    console.log('Chess game initialized successfully');
});