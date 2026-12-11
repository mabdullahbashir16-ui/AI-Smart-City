"""Run short demonstrations from all ten required project modules."""
from modules import (module1_foundations as m1, module2_search as m2,
                     module3_adversarial as m3, module4_optimization as m4,
                     module5_expert_fuzzy as m5, module6_machine_learning as m6,
                     module7_neural_network as m7, module8_reinforcement_learning as m8,
                     module9_vision_robotics as m9, module10_data_science as m10)

DEMOS = [m1.demo, m2.demo, m3.demo, m4.demo, m5.demo, m6.demo, m7.demo, m8.demo, m9.demo, m10.demo]

if __name__ == "__main__":
    for number, demo in enumerate(DEMOS, start=1):
        print(f"\nMODULE {number}")
        print("-" * 40)
        print(demo())
