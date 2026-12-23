# Bird Visual Intelligence Studio — 3-Minute Video Script

Hi everyone! I’m Ambika, and this is my Visual Intelligence Studio mini-project, called **Bird Visual Intelligence Studio**.

For this project, I chose to work with bird images, mainly because birding is something I’ve been interested in personally. I’ve been exploring birding through platforms like eBird and the Cornell Lab’s birding resources, and I wanted to connect that interest with what I was learning through this project.

Initially, I had a bigger idea. I wanted to build something that could connect bird exploration with bird identification, possibly using tools that people already use for birding. I also explored the idea of identifying birds through their calls or sounds instead of only using images. But connecting these different tools and making the whole system work together turned out to be much more complicated than I expected, even with AI assistance. Since my exams ended only on the 22nd, I also had limited time to take those ideas further.

So, I decided to focus on something I could build, test, and learn from properly: **an interactive visual explorer for bird images.**

I used the CUB-200-2011 dataset, which contains images belonging to 200 bird species. I prepared the dataset, generated thumbnails, and extracted different types of image features, including colour features, HOG features, and CLIP embeddings.

The idea was to explore how birds look similar or different depending on the features we use. In the application, I can arrange images in a grid, explore different feature representations, and use similarity-based arrangements to see which images appear related. I also built both Gradio and Streamlit interfaces so the project could be explored interactively.

**[Show the application and switch between the feature options.]**

What I found interesting was that similarity is not always the same thing as species identity. Two birds might look similar because of their colours or shapes, while a semantic representation such as CLIP can capture other visual similarities. Changing the feature representation can therefore change how we organise and interpret the same collection of images.

**[Click an image and demonstrate the similarity or exploration features.]**

One of the most valuable parts of this project was the process itself. Before starting, I was familiar with GitHub, but many other parts of the workflow were new to me. Setting up the Python environment, working with a large dataset, extracting features, building interactive applications, debugging errors, and getting everything running locally were all learning experiences.

I also used AI tools along the way, especially when I got stuck or needed help understanding errors and exploring possible approaches. But I learnt that using AI doesn't automatically make a complicated idea work. You still need to test things, understand the outputs, make decisions, and sometimes simplify your original plan.

Looking back, I would still love to explore bird-call identification and connect this project with the birding tools I already use. Given more time, I would also improve the identification workflow and investigate how useful these visual similarities are for actual bird observation.

Overall, this project was an amazing learning experience because I wasn't just learning concepts theoretically. I was learning by building something around a subject I genuinely enjoy.

Thank you for watching!