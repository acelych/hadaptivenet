from conductor import Conductor

if __name__ == "__main__":
    # The Conductor orchestrates everything based on an instruction YAML.
    # We pass the local instruct.yaml file created for this project wrapper.
    tar = Conductor('instruct.yaml')
    tar.run()