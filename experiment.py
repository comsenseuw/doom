import itertools as it
import os
import random
from collections import deque
from time import sleep, time

import numpy as np
import skimage.transform
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

import vizdoom as vzd

# --- Hyperparameters ---
learning_rate = 0.0001
discount_factor = 0.99
dropout_prob = 0.3
batch_size = 64
replay_memory_size = 100000

# --- Training regime ---
train_epochs = 50
steps_per_epoch = 2000
test_episodes_per_epoch = 10

# --- Other parameters ---
frame_repeat = 12
resolution = (48, 64) 
episodes_to_watch = 10

# --- File Paths ---
model_dir = "model"
model_filename = "5_epochs_basic.pth"
model_savefile = os.path.join(model_dir, model_filename)
os.makedirs(model_dir, exist_ok=True)

#config_file_path = os.path.join(vzd.scenarios_path, "basic.cfg")
config_file_path = os.path.join(vzd.scenarios_path, "simpler_basic.cfg")

# --- GPU setup ---
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"Using {DEVICE} device")
else:
    DEVICE = torch.device("cpu")
    print(f"Using {DEVICE} device")


def preprocess(img):
    img = skimage.transform.resize(img, resolution, anti_aliasing=False)
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    img = np.expand_dims(img, axis=0)
    return img
    
def create_simple_game(visible=False, mode=vzd.Mode.PLAYER):
    print("Initializing doom...")
    game = vzd.DoomGame()
    game.load_config(config_file_path)
    game.set_window_visible(visible)
    game.set_mode(mode)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
    game.init()
    print("Doom initialized.")
    return game

def test(game, agent, actions):
    print("\nTesting...")
    test_scores = []
    agent.q_net.eval() # Turn off dropout/batchnorm for testing
    
    for _ in trange(test_episodes_per_epoch, leave=False):
        game.new_episode()
        while not game.is_episode_finished():
            state = preprocess(game.get_state().screen_buffer)
            # Greedy action only for test
            best_action_index = agent.get_action(state, epsilon=0.0)
            game.make_action(actions[best_action_index], frame_repeat)
        r = game.get_total_reward()
        test_scores.append(r)

    agent.q_net.train() # Turn training mode back on
    test_scores = np.array(test_scores)
    print(
        "Results: mean: {:.1f} +/- {:.1f},".format(
            test_scores.mean(), test_scores.std()
        ),
        "min: %.1f" % test_scores.min(),
        "max: %.1f" % test_scores.max(),
    )

class PaperNet(nn.Module):
    def __init__(self, available_actions_count):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.relu2 = nn.ReLU()

        # Calculation for flattened dimension:
        # Input: (1, 48, 64)
        # Conv1: (32, 24, 32)
        # Conv2: (64, 12, 16)
        self.flatten_dim = 64 * 12 * 16

        self.fc = nn.Linear(self.flatten_dim, 512)
        self.relu3 = nn.ReLU()
        
        self.dropout = nn.Dropout(p=dropout_prob)

        self.output = nn.Linear(512, available_actions_count)

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.xavier_uniform_(self.output.weight)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        
        # Flatten
        x = x.view(-1, self.flatten_dim)
        
        # FC Block
        x = self.relu3(self.fc(x))
        x = self.dropout(x)
        
        return self.output(x)


class DQNAgent:
    def __init__(
        self,
        action_size,
        memory_size,
        batch_size,
        discount_factor,
        lr,
        model_savefile,
        epsilon=1,
        epsilon_decay=0.9996,
        epsilon_min=0.1,
    ):
        self.action_size = action_size
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.discount = discount_factor
        self.lr = lr
        self.memory = deque(maxlen=memory_size)
        
        # Loss function
        self.criterion = nn.MSELoss()

        # Initialize Networks
        self.q_net = PaperNet(action_size).to(DEVICE)
        self.target_net = PaperNet(action_size).to(DEVICE)

        # Load Weights
        if os.path.exists(model_savefile):
            print("Loading model from: ", model_savefile)
            weights = torch.load(model_savefile, map_location=DEVICE)
            self.q_net.load_state_dict(weights)
            self.target_net.load_state_dict(weights)
            self.epsilon = self.epsilon_min
        else:
            print("Initializing new model")
            self.update_target_net()

        self.opt = optim.RMSprop(self.q_net.parameters(), lr=self.lr)

    def get_action(self, state, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon

        if np.random.uniform() < epsilon:
            return random.choice(range(self.action_size))
        else:
            state = np.expand_dims(state, axis=0) # Add batch dimension
            state = torch.from_numpy(state).float().to(DEVICE)
            with torch.no_grad():
                q_values = self.q_net(state)
                action = torch.argmax(q_values).item()
            return action

    def update_target_net(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def append_memory(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        batch = np.array(batch, dtype=object)

        states = np.stack(batch[:, 0]).astype(float)
        actions = batch[:, 1].astype(int)
        rewards = batch[:, 2].astype(float)
        next_states = np.stack(batch[:, 3]).astype(float)
        dones = batch[:, 4].astype(bool)
        not_dones = ~dones

        states = torch.from_numpy(states).float().to(DEVICE)
        next_states = torch.from_numpy(next_states).float().to(DEVICE)
        rewards = torch.from_numpy(rewards).float().to(DEVICE)
        
        row_idx = np.arange(self.batch_size)

        # Y = r + gamma * max(Q_target(s', a'))
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            max_next_q_values = next_q_values.max(1)[0]
            
            # Use clone to avoid in-place modification of the memory buffer
            target_q_values = rewards.clone()
            target_q_values[not_dones] += self.discount * max_next_q_values[not_dones]

        # Current Q values
        current_q_values = self.q_net(states)
        # Select Q-values for the actions actually taken
        current_q_values = current_q_values[row_idx, actions]

        # Optimization step
        self.opt.zero_grad()
        loss = self.criterion(target_q_values, current_q_values)
        loss.backward()
        self.opt.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        else:
            self.epsilon = self.epsilon_min


def run(game, agent, actions, num_epochs, frame_repeat, steps_per_epoch):
    start_time = time()
    
    agent.q_net.train() # Ensure dropout is active

    for epoch in range(num_epochs):
        game.new_episode()
        train_scores = []
        global_step = 0
        print(f"\nEpoch #{epoch + 1}")

        for _ in trange(steps_per_epoch, leave=False):
            state = preprocess(game.get_state().screen_buffer)
            action_idx = agent.get_action(state)
            
            # Perform action
            reward = game.make_action(actions[action_idx], frame_repeat)
            done = game.is_episode_finished()

            if not done:
                next_state = preprocess(game.get_state().screen_buffer)
            else:
                next_state = np.zeros((1, 48, 64)).astype(np.float32)

            # Store in memory
            agent.append_memory(state, action_idx, reward, next_state, done)

            # Train
            agent.train()

            if done:
                train_scores.append(game.get_total_reward())
                game.new_episode()

            global_step += 1

        # Update Target Net per epoch
        agent.update_target_net()
        
        train_scores = np.array(train_scores)
        print(
            "Results: mean: {:.1f} +/- {:.1f},".format(
                train_scores.mean(), train_scores.std()
            ),
            "min: %.1f," % train_scores.min(),
            "max: %.1f," % train_scores.max(),
        )

        test(game, agent, actions)
        
        # Save model every epoch
        print("Saving the network weights to:", model_savefile)
        torch.save(agent.q_net.state_dict(), model_savefile)
            
        print("Total elapsed time: %.2f minutes" % ((time() - start_time) / 60.0))

    game.close()
    return agent, game


if __name__ == "__main__":
    # Initialize game
    game = create_simple_game(visible=False, mode=vzd.Mode.PLAYER)
    n = game.get_available_buttons_size()
    actions = [list(a) for a in it.product([0, 1], repeat=n)]
    
    # Initialize agent
    agent = DQNAgent(
        len(actions),
        lr=learning_rate,
        batch_size=batch_size,
        memory_size=replay_memory_size,
        discount_factor=discount_factor,
        model_savefile=model_savefile,
    )

    # Run training
    if not os.path.exists(model_savefile):
        agent, game = run(
            game,
            agent,
            actions,
            num_epochs=train_epochs,
            frame_repeat=frame_repeat,
            steps_per_epoch=steps_per_epoch,
        )

    # --- WATCH LOGIC ---
    print("\nTraining Finished. Starting Watch Mode...")
    game.close() # Close the headless game
    game = create_simple_game(visible=True, mode=vzd.Mode.ASYNC_PLAYER) 
    agent.q_net.eval() # Ensure dropout is off for watching

    for _ in range(episodes_to_watch):
        game.new_episode()
        while not game.is_episode_finished():
            state = preprocess(game.get_state().screen_buffer)
            best_action_index = agent.get_action(state, epsilon=0.0)

            # Use set_action + advance_action loop to render every frame smoothly
            game.set_action(actions[best_action_index])
            for _ in range(frame_repeat):
                game.advance_action()

        sleep(1.0)
        print("Total score: ", game.get_total_reward())
        
    game.close()