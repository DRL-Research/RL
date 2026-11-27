import os
from stable_baselines3 import PPO, DQN, A2C


class ModelType:
    PPO = "PPO"
    DQN = "DQN"
    A2C = "A2C"


class Model:
    def __init__(self, env, experiment_config):
        self.env = env
        self.experiment_config = experiment_config
        self.model = self.init_model()
    def init_model(self):
        model_params = self.define_model_params(self.experiment_config)
        match self.experiment_config.MODEL_TYPE:
            case ModelType.PPO:
                return PPO(policy="MlpPolicy", env=self.env, verbose=1, **model_params)
            case ModelType.DQN:
                return DQN(policy="MlpPolicy", env=self.env, verbose=1, **model_params)
            case ModelType.A2C:
                return A2C(policy="MlpPolicy", env=self.env, verbose=1, **model_params)
            case _:
                raise ValueError(f"{self.experiment_config.MODEL_TYPE} Unsupported model type")

    @staticmethod
    def define_model_params(experiment):
        if experiment.MODEL_TYPE != ModelType.DQN:
            model_params = {
                'learning_rate': experiment.LEARNING_RATE,
                'n_steps': experiment.N_STEPS,
                'batch_size': experiment.BATCH_SIZE
            }
        else:
            model_params = {
                'learning_rate': experiment.LEARNING_RATE,
                'batch_size': experiment.BATCH_SIZE
            }
        return model_params

    @staticmethod
    def get_latest_model(directory):
        """
        Get last model from all directory. file must end with .zip
        :param directory:
        :return: last model
        """
        files = []
        for root, dirs, filenames in os.walk(directory):
            for filename in filenames:
                if filename.endswith(".zip"):
                    files.append(os.path.join(root, filename))

        if not files:
            return None

        latest_file = max(files, key=os.path.getctime)
        print('Latest model:', latest_file)
        return latest_file

    def get_model_from_specific_directory(self, directory):
        """
        return the last model from specific directory

        :param directory:
        :return: last model
        """
        relevant_directory = os.chdir(directory)
        for file in os.listdir(relevant_directory):
            if file.endswith(".zip"):
                return file



def load_models(agent_model, master_model, load_dir):
    """Try loading agent and master model weights."""
    try:
        # SB3 ``load`` is a classmethod that RETURNS a new model; calling it on
        # an instance leaves that instance's weights untouched. Load in place.
        agent_model.set_parameters(f"{load_dir}_agent.pth")
        master_model.load(f"{load_dir}_master.pth")
        print(f"Loaded weights from {load_dir}.")
        return True
    except Exception as e:
        print(f"Failed to load weights: {e}")
        return False


def load_models_from_paths(agent_model, master_model, agent_path: str, master_path: str) -> bool:
    """Load from separate agent/master checkpoint paths (distinct directories allowed)."""
    try:
        agent_model.set_parameters(agent_path)  # in place; see load_models
        master_model.load(master_path)
        print(f"Loaded weights:\n  agent={agent_path}\n  master={master_path}")
        return True
    except Exception as e:
        print(f"Failed to load weights: {e}")
        return False

def save_models(agent_model, master_model, save_dir):
    """Save agent and master model weights."""
    agent_model.save(f"{save_dir}_agent.pth")
    master_model.save(f"{save_dir}_master.pth")
    print("Models saved.")