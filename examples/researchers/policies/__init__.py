"""Deterministic example researchers for the AutoResearch participant interface.

Each policy takes the packet directory (p), task.json metadata in the original
choice order (t) and public trial history (h). Grid policies propose complete
configurations and predict causes or interactions before editing. Discovery
policies return model source for review. Only Diagnosis reads train_x from
the packet. The caller owns all trial execution and feedback.
"""
