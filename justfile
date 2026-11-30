# Render a post to HTML next to its .qmd (default: the first post)
render file="posts/simbench-response-distributions.qmd":
    cd {{ parent_directory(file) }} && uv run --frozen --group post quarto render {{ file_name(file) }}

# Render both posts
render-posts:
    just render posts/simbench-response-distributions.qmd
    just render posts/simbench-group-differences.qmd
