Introduction

1.1. Background
Machine Learning has become a popular field in technology. The implementation of Machine Learning in problem solving is widely used, from simple problems like avoiding collisions, path finding, and navigation. These implementations help contribute in real life scenarios such as smart cars that can detect objects and avoid them. There are many algorithms that are used in Reinforcement Learning ML, such as Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC). 

1.2. Objective
Using Unity and ML-Agent, we can implement Reinforcement Learning Algorithms. Specifically in this project, they will be trained on a simple obstacle course with three possible actions: move right, jump, and squish. I aim to compare Proximal Policy Optimization (PPO) and Soft Actor-Critic (SAC), using ML-Agents in Unity in learning to navigate a simple obstacle course. The aim is to find which algorithm is more suitable in a situation like an obstacle course.

1.3. Scope
Focus: Navigation of a simple obstacle course.
Metrics: Cumulative reward and Loss Functions.
Limitations: Project timespan and hardware limitations.
Tools: Unity 2d, ML-Agents Toolkit, c# scripting, and python for data plotting. 

Literature review
2.1 Overview of Reinforcement Learning Models
Reinforcement learning in ML is a type of machine learning that allows the agent to make decisions by itself, it is given rewards as feedback whether the result is something good or something that it shouldn’t do (Sutton & Barto, 2018). With every feedback reward, it updates its policy to improve future decisions. There are generally two types of reinforcement learning, discrete and continuous. Discrete approach provides the agent with a finite set of possible actions, such as “Move right”, “Jump”, “Squish”, “Stay”. For continuous, the agent is allowed to choose between a range of real values, such as -1.0 to 1.0. Usually it can correspond to how much, how fast, and or how high an agent moves. 
ML-Agents provides built-in PPO and SAC as the reinforcement algorithms. PPO can be used in both discrete and continuous environments while SAC is designed for continuous action spaces. However, newer versions of SAC are being adapted for discrete. 

2.2 Justification of chosen Reinforcement Learning Models
PPO is a simple and stable algorithm, it is widely used as a baseline model due to its reliability. A study by Meyer et al. (2021) used PPO to navigate simulated parts in maritime environments. It shows positive results in navigating through collisions and path finding. PPO also works well in both continuous and discrete situations, making it a flexible model to use.
SAC, on the other hand, excels in situations where continuous control and exploration is the main goal. SAC uses reward maximization and entrophy in order to encourage exploring new strategies. Meyer et al. (2021) also used SAC to compare with PPO. SAC’s ability to explore was helpful in some situations. However, SAC in the navigation setting caused it to stop when faced with obstacles and find less optimal paths instead. 
In short, PPO is a great model with stability and SAC is suited to environments that need exploration.


Tools, Technologies, and Techniques
3.1 Tools
Unity, Unity scripting, ML-Agent toolkit, python virtual environment, and python pyplot were used for this research. Unity and Unity scripting was used to create the environment and decisions for the agents. ML-Agent toolkit provided the algorithms needed to train the agent. Training was done in a python virtual environment for consistency and efficiency. Python code and tensorflow were used to visualize the results of the models.

3.2 Overview of Reinforcement Learning Algorithms
3.2.1 Proximal Policy Optimization (PPO)
PPO is a policy-gradient method of reinforcement learning. It smooths out the policy changes by restricting how much it can change, making the learning more stable (Schulman et al., 2017). PPO can be used for both continuous and discrete situations which are both used in this research. 
The training process begins with collecting data by running the current policy through multiple episodes. The algorithm then computes Generalized Advantage Estimation (GAE), which estimates how much better or worse an action was compared to the expected value of the state. This advantage estimate guides how much each action should be reinforced or discouraged.
Next, PPO optimizes the policy using a clipped surrogate objective, which limits the size of policy updates to prevent the policy from changing too drastically. This clipping mechanism ensures more stable learning and avoids overly large gradient steps that could degrade performance.
Schulman’s paper detailed that they used multiple epochs per batch of data and there are optimization steps, making the PPO algorithm have a aBig O notation of O(NxExP), which represents the number of timesteps x number of epochs x cost of neural net update. 
````
3.2.2 Soft Actor-Critic (SAC)
SAC (Soft Actor-Critic) is an off-policy reinforcement learning algorithm designed for continuous action spaces. It is based on the maximum entropy framework, meaning it not only learns to maximize rewards but also encourages the policy to remain uncertain (i.e., exploratory) by maximizing entropy (Haarnoja et al., 2018). This leads to more robust and stable learning, especially in complex environments with continuous controls.
SAC learns three main components: a soft Q-function, a value function, and a stochastic policy. The Q-function learns to estimate the expected return including an entropy term, while the policy is optimized to both follow the Q-values and maximize entropy. A temperature parameter 𝛼 controls how much exploration is encouraged.
In each iteration, SAC samples batches from a replay buffer (off-policy), computes soft Bellman backups for the Q-values, and updates the actor to maximize both reward and entropy. The critic is trained using mean squared error on the soft Q-targets, and the actor is trained using the policy gradient derived from the Q-function and entropy term.
SAC's complexity is typically written as O(NxU), where N is the number of sampled transitions and U is the cost of neural network updates for both the actor and critics. Since SAC involves updating two Q-functions, a policy, and sometimes a temperature parameter, the cost per step is higher than PPO, but it benefits from greater sample efficiency due to its off-policy nature.


Methodology 
4.1 Prototypes and experimental setups
Throughout the development of this project, several prototypes were created to balance the complexity of the obstacle course and the reward-punishment system.
Version 1.0
The Obstacle course was overly complex, it included gaps that the agent can fall into, jumps and ducks that were near each other. The rewards were only given when the agent reached the Goal at the end of the course (+2f) and the agent was given a penalty (-1f)  and end the episode if they hit an obstacle. 

Unsurprisingly, the agent, named PPOv1, did poorly in the training. In 500.000 steps, it had only reached the second obstacle. It appeared to have reached a local minimum, where the agent believed it had optimized performance, despite still receiving negative rewards. Interestingly, it learned that jumping in place was safer than progressing—thus avoiding further penalties.

Version 1.1 
Improvements were made for the obstacle course. Checkpoints were added to encourage the agent to move forward to get more rewards. Checkpoints when passed provided 2 rewards, which I had hoped to encourage the agent to try to get past the obstacle instead of giving up and jumping around. However, PPOv2 did not improve in distance. Even with some modifications in the configurations, such as increasing or decreasing learning rate, entropy, and other variables, the performance was not as I wanted it to be. 

Version 1.2 
Rewards are added when the agent moves forward (+0.05f) and additional penalties are given if the agent does not progress (-0.025f). Encouraging the object to move forward is the main priority, as so far the agent has become scared of the obstacle and decided that jumping in place is the safest option. While this did encourage the agent to pass the first two obstacles, it did not go farther than that. 

Version 2.0 
I completely reworked the obstacle course. I made the distance between obstacles uniformed for simplicity, gaps are removed, and added Ray Tracing for the Agent. It was given 2 Ray Tracings, a forward one along the positive x axis to detect spikes and a 45 degree angle up to detect bars. The rewards are also adjusted, more rewards are added if the agent reaches a Checkpoint and Goal, harsher penalties if the Agent hits an obstacle, and adjusted rewards for moving forward and time penalties. PPOv4 improved significantly than its predecessors. However, it had trouble being consistent, as it can go past the 5th obstacle but would sometimes hit the fist obstacle and abort the episode. 

Final Version and training

![image](https://github.com/user-attachments/assets/0b31bd42-41f7-434e-9f39-e9e0f60aa665)

The final version was adapted from version 2.0, the only adjustments made were the rewards and punishments. 

The final obstacle course can be seen above, the agent is a black cube, red objects are obstacles, the white capsules are the checkpoints, and the green diamond is the goal. There are good combinations of jump to duck, duck to jump, jump to jump, and duck to duck obstacles. Different combinations allow more challenges for the Agents to overcome as it needs to learn to adapt to various situations. 

The final rewards are given out to the Agent as follows;
Hitting an Obstacle deducts 2f,
Reaching a Checkpoint grants 5f,
Reaching the Goal grants 10f,
Moving in the X axis grants 0.05f times the distance travelled since previous step,
Additional time penalty of 0.001f per step.
	
To compare them equally, all algorithms are given these following hyperparameters;
batch_size: 1024
buffer_size: 10240
learning_rate: 0.0003
beta: 0.005
epsilon: 0.2
lambd: 0.95
num_epoch: 3
maxSteps: 1.5e6

4.2 Data Collection and Analysis
Three Algorithms are trained in the obstacle course, Discrete PPO, Continuous PPO, and SAC. They are compared based on cumulative rewards, distance traveled, and their loss. All algorithms are trained on the same obstacle course individually and are trained for a maximum of 1.500.000 steps using Unity version 6000.0.40f1. Training was done using a virtual environment to ensure performance stability. Throughout training, the means of Cumulative Reward, Average X Distance, and steps are logged every 50 episodes. 

Data are visualized using python script in .ipynb using numpy and matplotlib.pyplot libraries.

5. Results and Analysis
	The final models used for this analysis are PPOv5p1 for Discrete PPO, PPOContinuous for Continuous PPO, and SACtestHeadless for SAC. 
5.1 Cumulative Rewards
![image](https://github.com/user-attachments/assets/17821de6-be21-430e-936a-dced6557c200)
Fig 2. Cumulative Results of all three models

Above shows the Cumulative Rewards of all three algorithms. The most prominent trend is that SAC performs significantly better than both PPO. At the end of 1.5e6 steps, it reached a high 70 point reward and peaked at around 1.2e6th step in the mid 70s. SAC manages to reach the goal in 1.5e6 frequently, unlike the PPO algorithms. However, it is unreliable as it fluctuates often. 

Both PPO Algorithms are not as successful as SAC. They start to struggle to obtain more rewards after a certain point. Discrete PPO performs better than PPO Continuous and manages to reach an average 20 rewards whereas Continuous PPO only managed half of it by the end of the training. 
![image](https://github.com/user-attachments/assets/4a7503ca-5c63-423e-8217-d67b04dd15eb)
Fig 3a. Histogram of Cumulative Result for Discrete PPO

![image](https://github.com/user-attachments/assets/d6a1f220-bee8-4682-aedd-3d70f85d5576)
Fig 3b. Histogram of Cumulative Result for Continuous PPO

![image](https://github.com/user-attachments/assets/5ec7875b-ced4-4a3e-bdab-3d4c6256cda0)
Fig 3c. Histogram of Cumulative Result for SAC

Above visualizes the histogram of the cumulative rewards. We can also see where the obstacles are based on the peak reward. For discrete PPO, it shows that it passed the first three obstacles easily, then it starts to struggle at the next two obstacles before finishing training. Continuous PPO seems to struggle at the first obstacle all throughout training. It spent the first 4 thousand steps trying to pass the first obstacle. And it never seems to fully master the first obstacle as it still struggles throughout the rest of the steps. It is quite inconsistent, as it sometimes can go through to the seventh obstacle but most of the time hits an earlier obstacle. SAC shows the most progress. By the histogram we can see that it manages to master the previous obstacles and rarely makes mistakes in further episode iterations.  

5.2 Distance Travelled

![image](https://github.com/user-attachments/assets/12baaedd-c201-4cea-87d6-6a893a82e1eb)

Fig 4. Average X Distance of all three models

The above graph shows the average x distance throughout training. SAC has the shortest episodes, meaning it uses more steps per episode. In total there  Just like for accumulated rewards, SAC is the best performing algorithm compared to both PPOs. However it has a consistency issue. PPO discrete manages an average distance of the mid 20s whereas PPO Continuous really struggles, only managing around the low 10s. This is because it is highly inconsistent at training, it fails multiple times at the first obstacle which brings down the average by a lot even though it manages to sometimes make it through the fourth or fifth obstacle.

5.3 Policy and Value Loss

![image](https://github.com/user-attachments/assets/c13b05ae-f1d0-4a61-a47a-45fca2ab8687)
Fig 5a. Policy Loss of Discrete PPO

![image](https://github.com/user-attachments/assets/926dd02f-bef9-4ff3-9c40-4384015ceb4f)
Fig 5b. Value Loss of Discrete PPO

![image](https://github.com/user-attachments/assets/729bef85-43bc-456b-a054-ab76c9824d5c)
Fig 6a. Policy Loss of Continuous PPO

![image](https://github.com/user-attachments/assets/627a6036-4ff9-4786-8840-43cf7d786756)
Fig 6b. Value Loss of Continuous PPO

![image](https://github.com/user-attachments/assets/f9de8c43-b36f-4526-9e16-035678ba542d)
Fig 7a. Policy Loss of SAC

![image](https://github.com/user-attachments/assets/be1a9534-6397-4dd6-b9bb-60b31aae81b9)
Fig 7b. Value Loss of SAC

Policy loss measures how much the updated policy deviates from the previous episode’s policy. Ideally, policy loss should start off high and decrease gradually, eventually becoming close to zero. Both PPOs have unstable policy loss, this isn’t necessarily bad, it might suggest that the PPOs are exploring which causes variance. Discrete PPO seems to have started to decrease, but then fluctuates again. SAC has the best policy loss, it indicates that the algorithm was able to learn confidently.

Value Loss measures how well the value function predicts the expected rewards, higher means that it is understanding the environment more. Both Continuous PPO and SAC’s value losses increase which is ideal. This shows that the models are understanding the environment better. Discrete PPO, however, has an interesting value loss. It seems to be improving as it should be up to the 450.000th mark, where it even began to plateau, but then drops significantly over the rest of the steps. 

5.4. Steps per episode

![image](https://github.com/user-attachments/assets/d95ea3ed-a32b-4fec-97f0-ffe464b81195)
Fig 8a. Episode Length of Discrete PPO

![image](https://github.com/user-attachments/assets/5a06b412-049d-4779-b41a-0f1b57bda91e)
Fig 8b. Episode Length of Continuous PPO

![image](https://github.com/user-attachments/assets/9359c048-e6a8-4f0f-812b-422c86dd6ef7)
Fig 8c. Episode Length of SAC
Discrete PPO shows an increase of episode length, meaning it is surviving for longer in the obstacle course. It has also begun to even out which means it is stuck or has found the best path. In this case, it repeatedly hits a certain obstacle. For both continuous models, it starts off high as continuous models tend to explore more at the beginning of training before learning the best route. This can be seen for SAC, as it gradually lowers and then comes back up due to the length of the obstacle course, and eventually it flattens out. However, for the case of the Continuous PPO, It seems like it remains low, possibly because it hasn’t had enough time in learning yet. 

5.5 Time Taken for Training
![image](https://github.com/user-attachments/assets/e7dd1dfd-f43c-4c5e-8820-f1baac4d6439)
Fig 9a. Training Time between 1e6 steps to 1.5e6 steps for SAC (resumed training)

![image](https://github.com/user-attachments/assets/270dc03d-88ca-4c78-9a9a-9f2b0489c7aa)
Fig 9b. Training Time between 1e6 steps to 1.5e6 steps for Continuous PPO (resumed training)

![image](https://github.com/user-attachments/assets/8c4e4bd5-9995-497e-b3fd-d7f847a32e7b)
Fig 9c. Training Time Between 1e6 and 1.5e6 for Discrete PPO (training started at step 1)

When training the agents, there is a noticeable difference of time and resources needed. Discrete PPO is the fastest to finish training out of the other algorithms, it takes roughly 5 hours to finish 1.5 million steps. Continuous PPO is slightly faster, around 4 hours. However, SAC takes a long time to finish 1.5 million steps, approximately 25 hours of training time was needed. 


6. Conclusions
SAC performs exceptionally better than both PPO models. It managed to be able to learn effectively in the number of maximum steps given. Its nature of storing its experiences in replay buffers are key in the training. However this makes the training significantly slower compared to PPO. While PPO was faster, it was worse in performance. However, if the metrics were time duration of training instead of maximum steps, then PPO might result in better and more consistent results. Even with limitations of steps, time, and hardware, the results remain positive. All of the agents have shown varied but promising results. 

Implementations of PPO and SAC as reinforcement learning algorithms have the potential to solve future problems. I believe that with more hyperparameter tunings and iterations, the agents are able to smoothly navigate through the obstacle course. More advanced environments, such as making the obstacles spawn randomly or randomizing the obstacle sizes, may result in a more robust and refined model.

Links and Files
Github Repo: https://github.com/NicoleMinarW/AdvancedToolsML
Related projects I referenced: 
https://github.com/xstreck1/flAppy-bIrd 
https://www.youtube.com/watch?v=RANRz9oyzko
https://github.com/negiyosai/Unity-ML-Agents 
https://www.youtube.com/watch?v=4YnuT5QMvM4 

References

[1] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms (arXiv preprint arXiv:1707.06347).[ https://arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347)
[2] Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor (arXiv preprint arXiv:1801.01290).[ https://arxiv.org/abs/1801.01290](https://arxiv.org/abs/1801.01290)
[3] Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press
[4] Meyer, J., et al. (2021). Comparing Deep Reinforcement Learning Algorithms’ Ability to Safely Navigate Challenging Waters. Frontiers in Robotics and AI, 8, 738113. https://doi.org/10.3389/frobt.2021.738113