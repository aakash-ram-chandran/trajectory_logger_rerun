# Trajectory Logger

## Overview

This repository provides tools to **log and visualize robot trajectories** during imitation learning and reinforcement learning episodes. It is designed to be platform-independent and does **not require ROS** for robot visualization, making it easy to use on **Windows, Linux, and macOS** without modification.

## Code files

- **`urdf_logger.py`**:  
    - Logs robot joint states and end-effector poses during training or evaluation episodes.
    - Stores trajectory data in a structured format for later analysis or visualization.
    - Simple API for integration with custom training loops or environments.

- **`sample_ui_integration.py`**:  
    - Demonstrates how to integrate the logger with a simple UI for real-time visualization.
    - Allows user to use UI based robot joint control
    - developers can integrate into their data collection pipeline and log all robot trajectory episodes.
    - Useful for debugging, demonstration, and qualitative analysis of robot motion.

## Installation

Clone the repository and install the required dependencies using `requirements.txt`:

```bash
git clone https://github.com/aakash-ram-chandran/trajectory_logger_rerun.git
cd trajectory_logger_rerun
pip install -r requirements.txt
```

## Usage and demo

1. **Demo logging of joint angles in a sinusoidal motion**

    ![Sinusoidal Motion Demo](gifs/sinusoidal_motion.gif)

    You can log a robot trajectory by running:
    ```bash
    python urdf_logger.py ./iiwa_description/kukaIiwa14.urdf
    ```
    The example urdf file is provided with the code in github repo.
    

2. **Sample UI integration to move robot joint angles**

    ![UI Integration Demo](gifs/sample_ui_control.gif)

    ```python
    python sample_ui_integration.py 
    ```
    Uses the provided example iiwa14 urdf file.

3. **Logging a Trajectory**
     ```python
     import rerun as rr
     from urdf_logger import URDFLogger

     # see rerun to learn more rerun and how to save data as rrd files or connect to existing gRPC rerun server
     # https://rerun.io/docs/getting-started/quick-start/python

     rr.init("RR_APP_NAME", spawn=True) 
     recording = rr.get_global_data_recording()
     logger = URDFLogger('my_robot.urdf')
     logger.log_static(recording=recording)
     for t in range(num_steps):
        joint_states = ...  # Get from your environment or controller
        logger.log_joint_configuration(joint_states, recording=recording)

     ```

## Why Use This?

- **Cross-platform**: Works out-of-the-box on Windows, Linux, and macOS.
- **No ROS Required**: Avoids the complexity and overhead of ROS/ROS2 installation for quick visualization.
- **Flexible**: Easily integrates with any Python-based RL or imitation learning framework.
- **Visualization**: Enables quick inspection of robot motion, helping to identify issues or improvements in learning algorithms.
- **Reproducibility**: Logs can be shared and replayed for consistent evaluation and comparison.

## Use Cases

- Visualizing robot motion during RL or imitation learning experiments.
- Debugging and analyzing learned policies.
- Sharing trajectory logs with collaborators for reproducibility.
- Creating demos or presentations of robot learning results.
- Can easily be extended to log camera frames, sensor values and more

## Contributing

Contributions and suggestions are welcome! Please open an issue or submit a pull request.

## License

This project is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Contact

For questions, collaborations, or open source contributions, feel free to contact me at [aakashramchandran@gmail.com](mailto:aakashramchandran@gmail.com).