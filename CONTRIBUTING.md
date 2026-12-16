# Contributing to AssetFurnace

Thanks for wanting to help. AssetFurnace turns a picture into a game-ready 3D model on your own machine.
The best contributions make that better for the people using it.

## Where your idea fits

| You have | Do this |
|---|---|
| A new tool, asset type or workflow | Build an [add-on](docs/add-ons.md). It lives in your repo, under your name, and we can list it for everyone. |
| A fix for something a user can run into | Open a small pull request. |
| A change to how the core works, a big clean-up, or a new project rule | Open an issue first. Please wait for a yes before you build it. |

The core is picture, model, finish, rig, moves and export. We keep it small so it stays reliable.

## What gets merged

- **It helps someone using AssetFurnace.** Tell us what they would notice.
- **It does one thing.** One fix, or a few closely related ones. Aim for under about 400 lines, tests included. If yours
  is bigger, tell us why it can't be split. It needs a strong reason.
- **You tried it for real, and we can see it.** If it changes a picture, a model or a rig, upload the picture you started
  from and a before and after. We can't see your files, so "worked on the wolf, not on the frog" only helps if you show
  us the wolf and the frog.
- **It has the test that proves it.** One good test beats twenty. We don't chase a coverage number, and we don't
  take pull requests that only add tests unless we asked for them.

Ideally, keep it to two open pull requests at a time, especially if you're new here. It helps everyone get a review.

AI-written code is welcome and encouraged. Just read it, run it, and be ready to explain it.

## What we'd love help with

- Trying AssetFurnace on Windows, Linux and AMD cards, and telling us what breaks
- Characters, creatures and props that come out wrong: send the picture and the result
- Add-ons for things we don't make yet
- Clearer guides for people new to 3D

## Good to know

- **Who decides:** [@Bingeljell](https://github.com/Bingeljell) maintains AssetFurnace and has the final say on what
  goes in, releases and plans. Everyone is welcome to help in issues. Please don't make promises for the project.
- **Helping run the project:** we'd love more hands, and that grows from trust. Send a few good changes, help people in
  issues or on Discord, and be easy to work with. When it feels right, we'll ask you, starting with something small like
  testing or reviewing. It's never about the number of commits or lines.
- **Links to other products:** we don't add them to the README. If your tool works with AssetFurnace, make it an add-on.
- **Saying no:** sometimes we'll turn down good work because we can't look after it. It isn't personal.
- **Say hi on [Discord](https://discord.gg/EuY9cQTRUt):** feel free to nudge us there as soon as you open a pull request.
- **Licence:** what you contribute is shared under the project's [Apache-2.0 licence](LICENSE). Only send work you
  have the right to share.

## Before you open a pull request

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

Please don't edit `CHANGELOG.md`. Write one line in your pull request on what users will notice, and we'll add it with
your name. [AGENTS.md](AGENTS.md) has the code layout and commit style.
