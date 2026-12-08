"""
Agents for Adversarial Hide & Seek. (Training lives outside this package: training.py and train.py.)

    agents/AgentBase.py        AgentBase (the interface every agent has), save / load / load_agent
    agents/AgentData.py        AgentData: the format a saved agent is pickled in
    agents/BaselineAgents.py   non-learning opponents: RandomAgent, AStarHider, AStarSeeker
    agents/hiders/             hider agents (one file per algorithm)
    agents/seekers/            seeker agents (one file per algorithm)
"""
from agents.AgentBase import MODEL_DIR, NUM_ACTIONS, SPECIAL_ABILITY, AgentBase, load_agent
from agents.BaselineAgents import AStarHider, AStarSeeker, RandomAgent

__all__ = ["AgentBase", "load_agent", "NUM_ACTIONS", "SPECIAL_ABILITY", "MODEL_DIR", "RandomAgent", "AStarHider", "AStarSeeker"]
