import mujoco
import mujoco.viewer
import numpy as np
import time
import torch
from actor import Actor
from critic import Critic

class Env():
    def __init__(self, headless=True):
        self.MAX_STEP = 10_000  # max steps per episode
        self.MAX_EPISODE = 10000000  # max episodes
        self.progressed_flag = True
        self.not_progressed_start_time = 0
        self.current_step = 0
        self.model_path = "/home/rey/isaacsim_ws/src/mujoco_menagerie/unitree_go2/scene.xml"
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.initial_position = np.array([ 
                                    0.0, 0.0, 0.38, 1.0, 0.0, 0.0, 0.0,
                                    0.0,  0.5, -1.0,  # FL
                                    0.0,  0.5, -1.0,  # FR
                                    0.0,  0.5, -1.0,  # RL
                                    0.0,  0.5, -1.0   # RR
                                ])
        self.data.qpos[:] = self.initial_position
        self.prev_pos = self.data.qpos[0]
        self.contact_wrench = {
                  "FL": np.random.rand(6),
                  "FR": np.random.rand(6),
                  "RL": np.random.rand(6),
                  "RR": np.random.rand(6)}
        self.headless = headless
        if not self.headless:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def reset(self):
        self.current_step = 0
        self.progressed_flag = True
        self.not_progressed_start_time = 0
        self.data.qpos[:] = self.initial_position
        self.prev_pos = self.data.qpos[0]
        self.data.qvel[:] = 0
        self.data.qacc[:] = 0
        self.contact_wrench = {
            "FL": np.random.rand(6),
            "FR": np.random.rand(6),
            "RL": np.random.rand(6),
            "RR": np.random.rand(6)}

    def get_wrench(self):
        for j in range(self.data.ncon):
            contact = self.data.contact[j]
            f_contact = np.zeros(6)  # [fx, fy, fz, tx, ty, tz]
            mujoco.mj_contactForce(self.model, self.data, j, f_contact)

            if contact.geom1 == 0:  # Check if geom1 is the ground
                if contact.geom2 == 20:
                    self.contact_wrench['FL'] = f_contact
                elif contact.geom2 == 32:
                    self.contact_wrench['FR'] = f_contact
                elif contact.geom2 == 44:
                    self.contact_wrench['RL'] = f_contact
                elif contact.geom2 == 56:
                    self.contact_wrench['RR'] = f_contact

    def step(self, action):
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data)
        if not self.headless:
            self.viewer.sync()
        self.current_step += 1

    def reward(self):  # reward based on forward motion in x direction
        forward_position = self.data.qpos[0]
        delta_forward_position = forward_position - self.prev_pos
        self.prev_pos = forward_position

        forward_velocity = self.data.qvel[0]
        forward_velocity_sign = 1 if forward_velocity > 0 else -1
        return forward_velocity_sign * (0.5 * forward_velocity ** 2) + delta_forward_position

    def terminate(self):
        if all(np.allclose(v, 0) for v in self.contact_wrench.values()): # robot's leg not touching the ground
            # print("Robot has fallen.")
            return True
        elif self.data.qpos[2] < 0.15 or self.data.qpos[2] > 0.5: # robot's body not in the valid height range
            # print("Robot is out of bounds.")
            return True
        elif self.data.qvel[0] < 0.1 and self.progressed_flag: # robot is not making good progress in speed for 300 steps
            # print("First time", self.data.qvel[0])
            self.progressed_flag = False
            self.not_progressed_start_time = self.current_step
        elif self.data.qvel[0] < 0.1 and not self.progressed_flag:
            # print(self.data.qvel[0], self.current_step, self.not_progressed_start_time)
            if self.current_step > self.not_progressed_start_time + 3000:
                # print("Robot is not making good progress.")
                return True
        return False

    def get_state(self):
        position = self.data.qpos
        velocity = self.data.qvel
        acceleration = self.data.qacc

        contact_wrench = np.array([])
        self.get_wrench()
        for i in self.contact_wrench:
            contact_wrench = np.append(contact_wrench, self.contact_wrench[i])
        state = np.concatenate((position, velocity, acceleration, contact_wrench))

        reward = self.reward()
        done = self.terminate()
        return state, reward, done


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = Env(headless=False)
    actor = Actor(state_dim=79, action_dim=12, lr=3e-4, gamma=0.99).to(device)
    critic = Critic(state_dim=79, lr=3e-4, gamma=0.99).to(device)

    for episode in range(env.MAX_EPISODE):
        env.reset()
        state, _, _ = env.get_state()
        total_reward = 0

        for step in range(env.MAX_STEP):
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            # print("Input state_tensor:", state_tensor)
            # print("Any NaN in state_tensor?", torch.isnan(state_tensor).any())
            # print("Any Inf in state_tensor?", torch.isinf(state_tensor).any())

            # Sample action and log_prob from actor
            with torch.no_grad():
                action_tensor, log_prob = actor.sample(state_tensor)

            action = action_tensor.cpu().numpy().flatten()
            env.step(action)
            next_state, reward, done = env.get_state()

            next_state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0).to(device)
            reward_tensor = torch.tensor([reward], dtype=torch.float32).to(device)
            done_tensor = torch.tensor([float(done)], dtype=torch.float32).to(device)

            # Critic TD update
            critic_loss = critic.train_td(state_tensor, reward_tensor, next_state_tensor, done_tensor)

            # Compute advantage for actor update
            with torch.no_grad():
                value = critic(state_tensor)
                next_value = critic(next_state_tensor)
                target = reward_tensor + critic.gamma * next_value * (1 - done_tensor)
                advantage = target - value

            # Actor TD update
            actor_loss = actor.train_td(state_tensor, action_tensor, advantage)

            total_reward += reward
            state = next_state

            if done:
                if episode % 1 == 0:
                    print(f"Episode {episode+1}, Actor Loss: {actor_loss:.2f}, Critic Loss: {critic_loss:.2f}, total reward: {total_reward:.2f}")
                break

        else:
            print(f"Episode {episode+1} reached max steps {env.MAX_STEP}, total reward: {total_reward:.2f}")

    print("Training complete.")
